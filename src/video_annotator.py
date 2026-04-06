"""
Annotated Video Generator for Gait Guardian.

Produces a video with:
    - Skeleton overlay (keypoint connections drawn on the person)
    - Phase label (P1-P5) with color coding
    - Prediction result (Normal/Abnormal + confidence)
    - Frame counter
    - Phase timeline bar at the bottom

Matches the style shown in the reference screenshot:
    Green "Supervised" label
    Green "Prediction: Abnormal (1.00)"
    Cyan  "Phase: P1"
    Cyan  "Frame: 17/640"
    Magenta skeleton with yellow keypoint dots

Usage:
    python -m src.video_annotator --video videos/001_color.mp4
    python -m src.video_annotator --video videos/001_color.mp4 --model BiLSTM
    python -m src.video_annotator --video videos/001_color.mp4 --model all
"""

import argparse
import os
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from tqdm import tqdm

from src.config import (
    VIDEO_DIR, RESULTS_DIR, MEDIAPIPE_TO_COCO17,
    NUM_KEYPOINTS, KEYPOINT_DIM, SEVERITY_LABELS,
)
from src.predict import preprocess_video, predict_single, AVAILABLE_MODELS
from src.phase_segmentation import (
    segment_phases, PHASE_NAMES, PHASE_COLORS_BGR,
)

# ─── Skeleton Connections (COCO-17 format) ───────────────────────────────────
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2),     # Nose to eyes
    (1, 3), (2, 4),     # Eyes to ears
    (5, 6),             # Shoulders
    (5, 7), (7, 9),     # Left arm
    (6, 8), (8, 10),    # Right arm
    (5, 11), (6, 12),   # Torso
    (11, 12),           # Hips
    (11, 13), (13, 15), # Left leg
    (12, 14), (14, 16), # Right leg
]

# Colors
SKELETON_COLOR = (255, 0, 255)   # Magenta
KEYPOINT_COLOR = (0, 255, 255)   # Yellow
TEXT_GREEN = (0, 255, 0)         # Green
TEXT_CYAN = (255, 255, 0)        # Cyan (BGR)
TEXT_WHITE = (255, 255, 255)
TEXT_RED = (0, 0, 255)
BG_COLOR = (0, 0, 0)            # Black background for text


def draw_skeleton(frame, keypoints_frame, min_confidence_dist=5.0):
    """Draw skeleton connections and keypoint dots on a frame.

    Args:
        frame: BGR image (H, W, 3)
        keypoints_frame: (17, 2) keypoint positions in pixel coords
    """
    # Draw connections
    for (i, j) in SKELETON_CONNECTIONS:
        pt1 = keypoints_frame[i]
        pt2 = keypoints_frame[j]

        # Skip if either point is zero (not detected)
        if np.all(pt1 == 0) or np.all(pt2 == 0):
            continue

        # Skip if points are too close (likely bad detection)
        dist = np.linalg.norm(pt1 - pt2)
        if dist < min_confidence_dist:
            continue

        pt1_int = tuple(pt1.astype(int))
        pt2_int = tuple(pt2.astype(int))
        cv2.line(frame, pt1_int, pt2_int, SKELETON_COLOR, 2, cv2.LINE_AA)

    # Draw keypoint dots
    for i in range(NUM_KEYPOINTS):
        pt = keypoints_frame[i]
        if np.all(pt == 0):
            continue
        pt_int = tuple(pt.astype(int))
        cv2.circle(frame, pt_int, 5, KEYPOINT_COLOR, -1, cv2.LINE_AA)
        cv2.circle(frame, pt_int, 5, (0, 0, 0), 1, cv2.LINE_AA)  # Black outline


def draw_text_with_bg(frame, text, pos, font_scale=0.7, color=TEXT_GREEN,
                      thickness=2, bg_alpha=0.6):
    """Draw text with semi-transparent background."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    x, y = pos
    # Draw background rectangle
    overlay = frame.copy()
    cv2.rectangle(overlay, (x - 4, y - text_h - 6), (x + text_w + 4, y + baseline + 4),
                  BG_COLOR, -1)
    cv2.addWeighted(overlay, bg_alpha, frame, 1 - bg_alpha, 0, frame)

    # Draw text
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def draw_phase_timeline(frame, phases, current_frame, total_frames,
                        bar_height=30, margin=10):
    """Draw a phase timeline bar at the bottom of the frame."""
    h, w = frame.shape[:2]
    bar_y = h - bar_height - margin
    bar_w = w - 2 * margin

    # Background
    overlay = frame.copy()
    cv2.rectangle(overlay, (margin, bar_y), (margin + bar_w, bar_y + bar_height),
                  (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Draw phase segments
    prev_phase = phases[0]
    segment_start = 0

    for i in range(1, total_frames):
        if i < len(phases) and (phases[i] != prev_phase or i == total_frames - 1):
            # Draw segment
            x_start = margin + int(segment_start / total_frames * bar_w)
            x_end = margin + int(i / total_frames * bar_w)
            color = PHASE_COLORS_BGR.get(prev_phase, (128, 128, 128))
            cv2.rectangle(frame, (x_start, bar_y + 2), (x_end, bar_y + bar_height - 2),
                         color, -1)

            # Label if segment is wide enough
            seg_width = x_end - x_start
            if seg_width > 30:
                label = f"P{prev_phase}"
                font_scale = 0.4
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                text_x = x_start + (seg_width - tw) // 2
                text_y = bar_y + (bar_height + th) // 2
                cv2.putText(frame, label, (text_x, text_y),
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale, TEXT_WHITE, 1, cv2.LINE_AA)

            prev_phase = phases[i] if i < len(phases) else prev_phase
            segment_start = i

    # Draw current position marker
    marker_x = margin + int(current_frame / total_frames * bar_w)
    cv2.line(frame, (marker_x, bar_y - 2), (marker_x, bar_y + bar_height + 2),
             TEXT_WHITE, 2, cv2.LINE_AA)
    # Triangle marker
    pts = np.array([
        [marker_x - 5, bar_y - 6],
        [marker_x + 5, bar_y - 6],
        [marker_x, bar_y - 1],
    ], np.int32)
    cv2.fillPoly(frame, [pts], TEXT_WHITE)

    # Border
    cv2.rectangle(frame, (margin, bar_y), (margin + bar_w, bar_y + bar_height),
                  (100, 100, 100), 1)


def generate_annotated_video(video_path, model_name="BiLSTM", output_path=None):
    """Generate an annotated video with skeleton, phase, and prediction overlays.

    Args:
        video_path: path to input video file
        model_name: model to use for prediction ("BiLSTM", "all", etc.)
        output_path: path to save output video (default: results/annotated_<name>.mp4)

    Returns:
        output_path: path to the generated video
    """
    video_path = Path(video_path)
    if not video_path.exists():
        print(f"[ERROR] Video not found: {video_path}")
        return None

    if output_path is None:
        output_path = RESULTS_DIR / f"annotated_{video_path.stem}.mp4"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"{'='*60}")
    print(f"  ANNOTATED VIDEO GENERATOR")
    print(f"{'='*60}")
    print(f"  Input:  {video_path}")
    print(f"  Output: {output_path}")
    print(f"  Model:  {model_name}")

    # ─── Step 1: Get prediction ──────────────────────────────────────────
    print("\n  Step 1: Running prediction...")
    preprocessed = preprocess_video(str(video_path))
    if preprocessed is None:
        return None

    if model_name == "all":
        predictions = {}
        for m in AVAILABLE_MODELS:
            try:
                predictions[m] = predict_single(m, preprocessed)
            except Exception as e:
                print(f"    [{m}] Error: {e}")
        # Use BiLSTM as the primary display
        primary_pred = predictions.get("BiLSTM", list(predictions.values())[0])
    else:
        primary_pred = predict_single(model_name, preprocessed)
        predictions = {model_name: primary_pred}

    bin_label = primary_pred["binary_prediction"]["label"]
    bin_conf = primary_pred["binary_prediction"]["abnormal_probability"]

    print(f"  Prediction: {bin_label} ({bin_conf:.2f})")

    # ─── Step 2: Extract keypoints frame-by-frame ────────────────────────
    print("\n  Step 2: Extracting keypoints and phase segmentation...")

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    # Extract keypoints for phase segmentation
    mp_pose = mp.solutions.pose
    cap = cv2.VideoCapture(str(video_path))

    all_keypoints = []
    all_frames = []

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        frame_idx = 0
        pbar = tqdm(total=total_frames, desc="  Extracting", unit="frame")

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
            frame_idx += 1
            pbar.update(1)

        pbar.close()

    cap.release()
    all_keypoints = np.array(all_keypoints, dtype=np.float32)
    total_frames = len(all_frames)

    # ─── Step 3: Phase segmentation ──────────────────────────────────────
    print("  Step 3: Segmenting phases...")
    phases, phase_info = segment_phases(all_keypoints, fps=fps, video_name=video_path.name)

    print(f"  Detected {len(phase_info)} phases:")
    for p in phase_info:
        print(f"    {p['name']:20s} | Frames {p['start_frame']:>4d}-{p['end_frame']:>4d} | {p['duration_sec']:.2f}s")

    # ─── Step 4: Generate annotated video ────────────────────────────────
    print(f"\n  Step 4: Writing annotated video ({total_frames} frames)...")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    for i in tqdm(range(total_frames), desc="  Writing", unit="frame"):
        frame = all_frames[i].copy()
        kp_frame = all_keypoints[i]
        phase = phases[i] if i < len(phases) else phases[-1]

        # Draw skeleton
        draw_skeleton(frame, kp_frame)

        # Draw text overlays (matching reference screenshot style)
        y_offset = 30

        # "Supervised" label
        draw_text_with_bg(frame, "Supervised", (10, y_offset),
                         font_scale=0.8, color=TEXT_GREEN, thickness=2)
        y_offset += 35

        # Prediction result
        pred_color = TEXT_GREEN if bin_label == "Abnormal" else TEXT_GREEN
        pred_text = f"Prediction: {bin_label} ({bin_conf:.2f})"
        draw_text_with_bg(frame, pred_text, (10, y_offset),
                         font_scale=0.8, color=TEXT_GREEN, thickness=2)
        y_offset += 35

        # Phase label
        phase_name = f"Phase: P{phase}"
        phase_color = PHASE_COLORS_BGR.get(phase, TEXT_CYAN)
        draw_text_with_bg(frame, phase_name, (10, y_offset),
                         font_scale=0.8, color=TEXT_CYAN, thickness=2)
        y_offset += 35

        # Frame counter
        frame_text = f"Frame: {i + 1}/{total_frames}"
        draw_text_with_bg(frame, frame_text, (10, y_offset),
                         font_scale=0.8, color=TEXT_CYAN, thickness=2)

        # Draw phase timeline at bottom
        draw_phase_timeline(frame, phases, i, total_frames)

        # Model name in top-right corner
        model_text = f"Model: {model_name}"
        (tw, _), _ = cv2.getTextSize(model_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        draw_text_with_bg(frame, model_text, (width - tw - 20, 30),
                         font_scale=0.6, color=TEXT_WHITE, thickness=1)

        # Severity in top-right below model
        sev_label = primary_pred["severity_prediction"]["label"]
        sev_text = f"Severity: {sev_label}"
        (tw, _), _ = cv2.getTextSize(sev_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        draw_text_with_bg(frame, sev_text, (width - tw - 20, 60),
                         font_scale=0.6, color=TEXT_WHITE, thickness=1)

        out.write(frame)

    out.release()

    # Re-encode to H.264 for browser compatibility
    try:
        import subprocess
        temp_path = str(output_path).replace(".mp4", "_temp.mp4")
        os.rename(str(output_path), temp_path)
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", temp_path, "-c:v", "libx264", "-preset", "fast",
             "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             str(output_path)],
            capture_output=True, text=True, timeout=120
        )
        if result.returncode == 0:
            os.remove(temp_path)
            print(f"\n  Re-encoded to H.264 for browser playback")
        else:
            # ffmpeg failed, restore original
            os.rename(temp_path, str(output_path))
            print(f"\n  ffmpeg re-encode failed, using mp4v codec")
    except (FileNotFoundError, Exception) as e:
        # ffmpeg not installed or other error, keep original
        if os.path.exists(temp_path):
            if not os.path.exists(str(output_path)):
                os.rename(temp_path, str(output_path))
            else:
                os.remove(temp_path)
        print(f"\n  ffmpeg not available, using mp4v codec (may not play in browser)")

    print(f"  Annotated video saved to: {output_path}")
    print(f"{'='*60}")

    # Save phase info JSON
    phase_json_path = RESULTS_DIR / f"phases_{video_path.stem}.json"
    import json
    with open(phase_json_path, "w") as f:
        json.dump({
            "video": video_path.name,
            "fps": fps,
            "total_frames": total_frames,
            "prediction": primary_pred,
            "phases": phase_info,
        }, f, indent=2)
    print(f"  Phase data saved to: {phase_json_path}")

    return str(output_path)


def main():
    parser = argparse.ArgumentParser(description="Generate annotated gait analysis video")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--model", type=str, default="BiLSTM",
                        choices=AVAILABLE_MODELS + ["all"],
                        help="Model for prediction (default: BiLSTM)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output video path (default: results/annotated_<name>.mp4)")
    args = parser.parse_args()

    generate_annotated_video(args.video, args.model, args.output)


if __name__ == "__main__":
    main()
