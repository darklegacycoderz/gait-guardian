"""
Gait Guardian - Web Demo
Flask application for Parkinson's gait analysis using trained models.

Supports all 6 models: BiLSTM, 1D-CNN, MLP, Random Forest, XGBoost, SVM
Includes TUG phase segmentation and annotated video generation.

Usage:
    python app.py
    Then open http://localhost:5000 in your browser
"""

import os
import json
import time
import tempfile
import uuid
import threading
import numpy as np
import pandas as pd
import torch
import joblib
import cv2
import mediapipe as mp_mediapipe
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file, url_for

from src.config import (
    MODEL_DIR, PROCESSED_DIR, RESULTS_DIR, SEQUENCE_LENGTH,
    SEVERITY_LABELS, NUM_SEVERITY_CLASSES,
    LABEL_ABNORMAL_XLSX, TABULAR_FEATURE_COLS,
    MEDIAPIPE_TO_COCO17, NUM_KEYPOINTS, KEYPOINT_DIM,
)
from src.extract_keypoints import extract_keypoints_from_video
from src.preprocess import normalize_keypoints, resample_sequence
from src.feature_engineering import extract_statistical_features, combine_features
from src.model import GaitLSTM
from src.model_cnn import GaitCNN1D
from src.model_mlp import GaitMLP
from src.phase_segmentation import segment_phases, PHASE_NAMES, PHASE_COLORS_BGR
from src.calibrate import calibrate_binary_prob, calibrate_severity_probs, load_calibrator
from src.video_annotator import (
    draw_skeleton, draw_text_with_bg, draw_phase_timeline,
    SKELETON_COLOR, KEYPOINT_COLOR, TEXT_GREEN, TEXT_CYAN, TEXT_WHITE,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500MB max upload

# Directory for annotated video outputs (served to browser)
ANNOTATED_DIR = RESULTS_DIR / "annotated_web"
ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

# Track annotation jobs: job_id -> {"status": ..., "path": ..., "error": ...}
annotation_jobs = {}

# ─── Global Model Cache ──────────────────────────────────────────────────────
LOADED_MODELS = {}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model metadata for the UI
MODEL_INFO = {
    "BiLSTM": {
        "type": "deep_sequential",
        "description": "Bidirectional LSTM - captures long-range temporal gait patterns",
        "color": "#2196F3",
    },
    "1D-CNN": {
        "type": "deep_sequential",
        "description": "1D Convolutional Network - detects local motion patterns",
        "color": "#FF5722",
    },
    "MLP": {
        "type": "deep_statistical",
        "description": "Multi-Layer Perceptron - neural network on statistical features",
        "color": "#4CAF50",
    },
    "random_forest": {
        "type": "traditional",
        "description": "Random Forest - ensemble of decision trees",
        "color": "#FF9800",
    },
    "xgboost": {
        "type": "traditional",
        "description": "XGBoost - gradient boosted trees",
        "color": "#9C27B0",
    },
    "svm": {
        "type": "traditional",
        "description": "Support Vector Machine - kernel-based classifier",
        "color": "#795548",
    },
}


def load_model(model_name: str):
    """Load a model from disk (cached after first load)."""
    if model_name in LOADED_MODELS:
        return LOADED_MODELS[model_name]

    if model_name == "BiLSTM":
        model = GaitLSTM().to(DEVICE)
        checkpoint = torch.load(MODEL_DIR / "BiLSTM_best.pt", map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        LOADED_MODELS[model_name] = ("sequential", model)

    elif model_name == "1D-CNN":
        model = GaitCNN1D().to(DEVICE)
        checkpoint = torch.load(MODEL_DIR / "1D-CNN_best.pt", map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        LOADED_MODELS[model_name] = ("sequential", model)

    elif model_name == "MLP":
        # Need to determine input dim from saved data
        tab_mean = np.load(PROCESSED_DIR / "tabular_mean.npy")
        input_dim = 340 + len(tab_mean)  # statistical + tabular
        model = GaitMLP(input_dim=input_dim).to(DEVICE)
        checkpoint = torch.load(MODEL_DIR / "MLP_best.pt", map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        LOADED_MODELS[model_name] = ("mlp", model)

    elif model_name in ("random_forest", "xgboost", "svm"):
        model_dir = MODEL_DIR / model_name
        bin_model = joblib.load(model_dir / "binary_model.pkl")
        sev_model = joblib.load(model_dir / "severity_model.pkl")
        LOADED_MODELS[model_name] = ("traditional", (bin_model, sev_model))

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return LOADED_MODELS[model_name]


def lookup_tabular_features(video_name):
    """Try to find tabular gait features for this video from the Excel file.

    Matches by video ID (e.g., "001" from "001_color.mp4").
    Returns numpy array of z-scored features, or None if not found.
    """
    try:
        if not LABEL_ABNORMAL_XLSX.exists():
            return None

        df = pd.read_excel(LABEL_ABNORMAL_XLSX, sheet_name="Machine automatic")

        video_id = video_name.split("_color")[0]
        video_id = video_id.replace(".mp4", "").replace(".avi", "").replace(".mov", "")
        video_id = video_id.zfill(3)

        df["video_id"] = df["NO."].astype(str).str.replace("_color.json", "", regex=False)
        df["video_id"] = df["video_id"].str.zfill(3)

        row = df[df["video_id"] == video_id]
        if row.empty:
            return None

        tabular = []
        for col in TABULAR_FEATURE_COLS:
            val = row.iloc[0].get(col, 0)
            tabular.append(float(val) if pd.notna(val) else 0.0)
        tabular = np.array(tabular, dtype=np.float32)

        tab_mean = np.load(PROCESSED_DIR / "tabular_mean.npy")
        tab_std = np.load(PROCESSED_DIR / "tabular_std.npy")
        tabular = (tabular - tab_mean) / tab_std

        return tabular
    except Exception:
        return None


def lookup_ground_truth(video_name):
    """Look up ground truth labels for a video from label_parameters_abnormal.xlsx.

    Returns dict with binary label, or None if not found.
    """
    try:
        video_id = video_name.split("_color")[0]
        video_id = video_id.replace(".mp4", "").replace(".avi", "").replace(".mov", "")
        video_id = video_id.zfill(3)

        gt = {"video_id": video_id}

        # Binary label from label_parameters_abnormal.xlsx
        if LABEL_ABNORMAL_XLSX.exists():
            df = pd.read_excel(LABEL_ABNORMAL_XLSX, sheet_name="Machine automatic")
            df["video_id"] = df["NO."].astype(str).str.replace("_color.json", "", regex=False)
            df["video_id"] = df["video_id"].str.zfill(3)
            row = df[df["video_id"] == video_id]
            if not row.empty:
                binary_val = int(row.iloc[0]["Gait abnormal(golden)"])
                gt["binary_label"] = "Abnormal" if binary_val == 1 else "Normal"
                gt["binary_value"] = binary_val

        if len(gt) > 1:  # has more than just video_id
            return gt
        return None
    except Exception as e:
        print(f"  [WARN] Ground truth lookup failed: {e}")
        return None


def preprocess_video(video_path: str, video_name: str = None):
    """Extract keypoints and preprocess a video file.

    Returns dict with all preprocessed data needed by different models.
    Uses real tabular features from Excel when available.
    """
    keypoints = extract_keypoints_from_video(Path(video_path))

    if keypoints.shape[0] == 0:
        return None

    # Normalize and resample
    kp_norm = normalize_keypoints(keypoints)
    kp_resampled = resample_sequence(kp_norm, SEQUENCE_LENGTH)
    kp_flat = kp_resampled.reshape(SEQUENCE_LENGTH, -1)  # (130, 34)

    # Try to look up real tabular features from the Excel file
    tabular = None
    has_tabular = False
    if video_name:
        tabular = lookup_tabular_features(video_name)
        has_tabular = tabular is not None

    if tabular is None:
        tab_mean = np.load(PROCESSED_DIR / "tabular_mean.npy")
        tabular = np.zeros(len(tab_mean), dtype=np.float32)

    # Statistical features for MLP/traditional
    kp_flat_expanded = kp_flat[np.newaxis, ...]  # (1, 130, 34)
    stat_features = extract_statistical_features(kp_flat_expanded)[0]  # (340,)
    combined = np.concatenate([stat_features, tabular])  # (351,)

    return {
        "kp_flat": kp_flat,
        "tabular": tabular,
        "combined": combined,
        "num_frames": int(keypoints.shape[0]),
        "has_tabular": has_tabular,
        "video_name": video_name or "unknown",
    }


def predict_with_model(model_name: str, preprocessed: dict):
    """Run prediction using a specific model.

    Returns dict with binary and severity predictions, including calibrated confidence.
    """
    model_type, model = load_model(model_name)
    start = time.time()

    bin_logit = None
    sev_logits_np = None

    if model_type == "sequential":
        # BiLSTM or 1D-CNN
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

        bin_prob = bin_model.predict_proba(features)[0, 1]
        sev_probs = sev_model.predict_proba(features)[0]

        # Pad if model outputs fewer classes than expected
        if len(sev_probs) < NUM_SEVERITY_CLASSES:
            padded = np.zeros(NUM_SEVERITY_CLASSES)
            padded[:len(sev_probs)] = sev_probs
            sev_probs = padded

    inference_time = time.time() - start
    sev_class = int(np.argmax(sev_probs))

    # Apply calibration
    cal_bin_prob = calibrate_binary_prob(model_name, bin_prob, raw_logit=bin_logit)
    cal_sev_probs = calibrate_severity_probs(model_name, sev_probs, raw_logits=sev_logits_np)
    cal_sev_class = int(np.argmax(cal_sev_probs))
    has_calibration = load_calibrator(model_name, "binary") is not None

    return {
        "model": model_name,
        "inference_time_ms": round(inference_time * 1000, 1),
        "is_calibrated": has_calibration,
        "binary": {
            "label": "Abnormal" if bin_prob > 0.5 else "Normal",
            "confidence": round(float(max(bin_prob, 1 - bin_prob)), 4),
            "abnormal_probability": round(float(bin_prob), 4),
            "is_abnormal": bool(bin_prob > 0.5),
            "calibrated_confidence": round(float(max(cal_bin_prob, 1 - cal_bin_prob)), 4),
            "calibrated_abnormal_probability": round(float(cal_bin_prob), 4),
        },
        "severity": {
            "class": sev_class,
            "label": SEVERITY_LABELS[sev_class],
            "confidence": round(float(sev_probs[sev_class]), 4),
            "calibrated_class": cal_sev_class,
            "calibrated_label": SEVERITY_LABELS[cal_sev_class],
            "calibrated_confidence": round(float(cal_sev_probs[cal_sev_class]), 4),
            "probabilities": {
                SEVERITY_LABELS[i]: round(float(sev_probs[i]), 4)
                for i in range(min(len(sev_probs), NUM_SEVERITY_CLASSES))
            },
            "calibrated_probabilities": {
                SEVERITY_LABELS[i]: round(float(cal_sev_probs[i]), 4)
                for i in range(min(len(cal_sev_probs), NUM_SEVERITY_CLASSES))
            },
        },
    }


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Render the main page."""
    return render_template("index.html", models=MODEL_INFO)


@app.route("/predict", methods=["POST"])
def predict():
    """Handle video upload and return predictions."""
    if "video" not in request.files:
        return jsonify({"error": "No video file uploaded"}), 400

    video_file = request.files["video"]
    if video_file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    model_name = request.form.get("model", "BiLSTM")
    if model_name not in MODEL_INFO:
        return jsonify({"error": f"Unknown model: {model_name}"}), 400

    # Save uploaded video to temp file
    suffix = Path(video_file.filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        video_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        # Preprocess (with video name for tabular feature lookup)
        preprocessed = preprocess_video(tmp_path, video_name=video_file.filename)
        if preprocessed is None:
            return jsonify({"error": "No pose detected in video. Ensure the person is fully visible."}), 400

        # Predict
        result = predict_with_model(model_name, preprocessed)
        result["video_name"] = video_file.filename
        result["total_frames"] = preprocessed["num_frames"]
        result["has_tabular_features"] = preprocessed.get("has_tabular", False)

        # Look up ground truth labels if available
        gt = lookup_ground_truth(video_file.filename)
        if gt:
            result["ground_truth"] = gt

        # Phase segmentation
        try:
            raw_kp = extract_keypoints_from_video(Path(tmp_path))
            cap = cv2.VideoCapture(tmp_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.release()

            phases_array, phase_info = segment_phases(raw_kp, fps=fps, video_name=video_file.filename)
            # Convert phase_info for the frontend
            result["phases"] = []
            for p in phase_info:
                phase_name_short = p["name"].split(": ", 1)[1] if ": " in p["name"] else p["name"]
                result["phases"].append({
                    "phase": p["phase"],
                    "name": phase_name_short,
                    "start_frame": p["start_frame"],
                    "end_frame": p["end_frame"],
                    "duration_sec": p["duration_sec"],
                })
        except Exception as e:
            print(f"  [WARN] Phase segmentation failed: {e}")
            result["phases"] = []

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    finally:
        # Clean up temp file
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@app.route("/predict_all", methods=["POST"])
def predict_all():
    """Run prediction with ALL models for comparison."""
    if "video" not in request.files:
        return jsonify({"error": "No video file uploaded"}), 400

    video_file = request.files["video"]
    if video_file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    suffix = Path(video_file.filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        video_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        preprocessed = preprocess_video(tmp_path, video_name=video_file.filename)
        if preprocessed is None:
            return jsonify({"error": "No pose detected in video."}), 400

        results = []
        for model_name in MODEL_INFO:
            try:
                result = predict_with_model(model_name, preprocessed)
                result["video_name"] = video_file.filename
                result["total_frames"] = preprocessed["num_frames"]
                results.append(result)
            except Exception as e:
                import traceback
                print(f"[ERROR] Model {model_name} failed: {e}")
                traceback.print_exc()
                results.append({
                    "model": model_name,
                    "error": str(e),
                })

        # Look up ground truth
        gt = lookup_ground_truth(video_file.filename)
        response = {"results": results, "video_name": video_file.filename}
        if gt:
            response["ground_truth"] = gt
        return jsonify(response)

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@app.route("/health")
def health():
    """Health check endpoint."""
    available_models = []
    for name in MODEL_INFO:
        try:
            load_model(name)
            available_models.append(name)
        except Exception:
            pass

    return jsonify({
        "status": "ok",
        "device": str(DEVICE),
        "available_models": available_models,
    })


# ─── Annotated Video Generation ──────────────────────────────────────────────

def _generate_annotated_video_task(job_id, video_path, video_filename, model_name):
    """Background task to generate annotated video with skeleton + phase overlay."""
    try:
        annotation_jobs[job_id]["status"] = "processing"

        # Get prediction
        preprocessed = preprocess_video(video_path, video_name=video_filename)
        if preprocessed is None:
            annotation_jobs[job_id] = {"status": "error", "error": "No pose detected"}
            return

        primary_pred = predict_with_model(model_name, preprocessed)
        bin_label = primary_pred["binary"]["label"]
        bin_conf = primary_pred["binary"]["abnormal_probability"]

        # Extract keypoints frame by frame with MediaPipe
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        mp_pose = mp_mediapipe.solutions.pose
        cap = cv2.VideoCapture(video_path)

        all_keypoints = []
        all_frames = []

        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = pose.process(frame_rgb)

                kp = np.zeros((NUM_KEYPOINTS, KEYPOINT_DIM), dtype=np.float32)
                if results.pose_landmarks:
                    h, w = frame.shape[:2]
                    for mp_idx, coco_idx in MEDIAPIPE_TO_COCO17.items():
                        lm = results.pose_landmarks.landmark[mp_idx]
                        kp[coco_idx, 0] = lm.x * w
                        kp[coco_idx, 1] = lm.y * h

                all_keypoints.append(kp)
                all_frames.append(frame)

        cap.release()
        all_keypoints = np.array(all_keypoints, dtype=np.float32)
        total_frames = len(all_frames)

        annotation_jobs[job_id]["status"] = "segmenting"

        # Phase segmentation
        phases, phase_info = segment_phases(all_keypoints, fps=fps, video_name=video_filename)

        annotation_jobs[job_id]["status"] = "rendering"

        # Write annotated video
        output_path = str(ANNOTATED_DIR / f"{job_id}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        sev_label = primary_pred["severity"]["label"]

        for i in range(total_frames):
            frame = all_frames[i].copy()
            kp_frame = all_keypoints[i]
            phase = phases[i] if i < len(phases) else phases[-1]

            # Draw skeleton
            draw_skeleton(frame, kp_frame)

            # Text overlays
            y_offset = 30
            draw_text_with_bg(frame, "Supervised", (10, y_offset),
                             font_scale=0.8, color=TEXT_GREEN, thickness=2)
            y_offset += 35

            pred_text = f"Prediction: {bin_label} ({bin_conf:.2f})"
            draw_text_with_bg(frame, pred_text, (10, y_offset),
                             font_scale=0.8, color=TEXT_GREEN, thickness=2)
            y_offset += 35

            phase_name = f"Phase: P{phase}"
            draw_text_with_bg(frame, phase_name, (10, y_offset),
                             font_scale=0.8, color=TEXT_CYAN, thickness=2)
            y_offset += 35

            frame_text = f"Frame: {i + 1}/{total_frames}"
            draw_text_with_bg(frame, frame_text, (10, y_offset),
                             font_scale=0.8, color=TEXT_CYAN, thickness=2)

            # Phase timeline at bottom
            draw_phase_timeline(frame, phases, i, total_frames)

            # Model name top-right
            model_text = f"Model: {model_name}"
            (tw, _), _ = cv2.getTextSize(model_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            draw_text_with_bg(frame, model_text, (width - tw - 20, 30),
                             font_scale=0.6, color=TEXT_WHITE, thickness=1)

            sev_text = f"Severity: {sev_label}"
            (tw, _), _ = cv2.getTextSize(sev_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            draw_text_with_bg(frame, sev_text, (width - tw - 20, 60),
                             font_scale=0.6, color=TEXT_WHITE, thickness=1)

            out.write(frame)

        out.release()

        # Convert mp4v to browser-compatible H.264
        h264_path = str(ANNOTATED_DIR / f"{job_id}_h264.mp4")
        converted = False
        import subprocess

        # Try ffmpeg first
        try:
            result = subprocess.run(
                ["ffmpeg", "-y", "-i", output_path, "-c:v", "libx264",
                 "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", h264_path],
                capture_output=True, text=True, timeout=300,
            )
            if result.returncode == 0 and os.path.exists(h264_path):
                os.unlink(output_path)
                output_path = h264_path
                converted = True
                print(f"  [Video] Re-encoded with ffmpeg (H.264)")
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        # Try imageio-ffmpeg as fallback
        if not converted:
            try:
                from imageio_ffmpeg import get_ffmpeg_exe
                ffmpeg_bin = get_ffmpeg_exe()
                result = subprocess.run(
                    [ffmpeg_bin, "-y", "-i", output_path, "-c:v", "libx264",
                     "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
                     "-movflags", "+faststart", h264_path],
                    capture_output=True, text=True, timeout=300,
                )
                if result.returncode == 0 and os.path.exists(h264_path):
                    os.unlink(output_path)
                    output_path = h264_path
                    converted = True
                    print(f"  [Video] Re-encoded with imageio-ffmpeg (H.264)")
            except (ImportError, FileNotFoundError, subprocess.TimeoutExpired):
                pass

        if not converted:
            print(f"  [Video] WARNING: No ffmpeg available. Video may not play in browser.")
            print(f"  Install ffmpeg: pip install imageio-ffmpeg  OR  winget install ffmpeg")
            # Clean up failed h264 file
            if os.path.exists(h264_path):
                os.unlink(h264_path)

        # Build phase info for response
        phases_data = []
        for p in phase_info:
            phase_name_short = p["name"].split(": ", 1)[1] if ": " in p["name"] else p["name"]
            phases_data.append({
                "phase": p["phase"],
                "name": phase_name_short,
                "start_frame": p["start_frame"],
                "end_frame": p["end_frame"],
                "duration_sec": p["duration_sec"],
            })

        annotation_jobs[job_id] = {
            "status": "done",
            "path": output_path,
            "phases": phases_data,
            "total_frames": total_frames,
            "fps": fps,
            "prediction": {
                "label": bin_label,
                "confidence": bin_conf,
                "severity": sev_label,
            },
        }

    except Exception as e:
        annotation_jobs[job_id] = {"status": "error", "error": str(e)}

    finally:
        # Clean up temp video
        try:
            if os.path.exists(video_path):
                os.unlink(video_path)
        except OSError:
            pass


@app.route("/annotate", methods=["POST"])
def annotate():
    """Start annotated video generation (returns a job_id to poll)."""
    if "video" not in request.files:
        return jsonify({"error": "No video file uploaded"}), 400

    video_file = request.files["video"]
    if video_file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    model_name = request.form.get("model", "BiLSTM")
    if model_name not in MODEL_INFO:
        return jsonify({"error": f"Unknown model: {model_name}"}), 400

    suffix = Path(video_file.filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        video_file.save(tmp.name)
        tmp_path = tmp.name

    job_id = str(uuid.uuid4())[:8]
    annotation_jobs[job_id] = {"status": "queued"}

    # Run in background thread
    thread = threading.Thread(
        target=_generate_annotated_video_task,
        args=(job_id, tmp_path, video_file.filename, model_name),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id, "status": "queued"})


@app.route("/annotate_status/<job_id>")
def annotate_status(job_id):
    """Check status of an annotation job."""
    job = annotation_jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404

    resp = {"status": job["status"]}

    if job["status"] == "done":
        resp["video_url"] = url_for("serve_annotated_video", job_id=job_id)
        resp["phases"] = job.get("phases", [])
        resp["total_frames"] = job.get("total_frames", 0)
        resp["fps"] = job.get("fps", 30)
        resp["prediction"] = job.get("prediction", {})

    elif job["status"] == "error":
        resp["error"] = job.get("error", "Unknown error")

    return jsonify(resp)


@app.route("/annotated_video/<job_id>")
def serve_annotated_video(job_id):
    """Serve the generated annotated video file."""
    job = annotation_jobs.get(job_id)
    if not job or job.get("status") != "done":
        return jsonify({"error": "Video not ready"}), 404

    video_path = job.get("path")
    if not video_path or not os.path.exists(video_path):
        return jsonify({"error": "Video file not found"}), 404

    return send_file(video_path, mimetype="video/mp4", as_attachment=False)


if __name__ == "__main__":
    print("=" * 50)
    print("  Gait Guardian - Web Demo")
    print("=" * 50)
    print(f"  Device: {DEVICE}")
    print(f"  Models dir: {MODEL_DIR}")
    print(f"  Open: http://localhost:5000")
    print("=" * 50)
    app.run(debug=False, host="0.0.0.0", port=5000)
