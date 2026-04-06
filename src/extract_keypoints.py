"""
Step 1: Extract body keypoints from TUG test videos using MediaPipe BlazePose.
Saves per-video keypoint sequences as .npy files in data/processed/keypoints_raw/.

Usage:
    python -m src.extract_keypoints
    python -m src.extract_keypoints --video_dir path/to/videos --limit 10
"""

import argparse
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
from tqdm import tqdm

from src.config import (
    VIDEO_DIR, PROCESSED_DIR, MEDIAPIPE_TO_COCO17,
    NUM_KEYPOINTS, KEYPOINT_DIM,
)

RAW_KP_DIR = PROCESSED_DIR / "keypoints_raw"


def extract_keypoints_from_video(video_path: Path) -> np.ndarray:
    """Extract 17 COCO keypoints (x, y) per frame from a video using MediaPipe."""
    mp_pose = mp.solutions.pose
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"  [WARN] Cannot open {video_path.name}")
        return np.empty((0, NUM_KEYPOINTS, KEYPOINT_DIM))

    frames_keypoints = []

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

            frames_keypoints.append(kp)

    cap.release()
    return np.array(frames_keypoints, dtype=np.float32)  # (T, 17, 2)


def main():
    parser = argparse.ArgumentParser(description="Extract keypoints from TUG videos")
    parser.add_argument("--video_dir", type=str, default=str(VIDEO_DIR))
    parser.add_argument("--limit", type=int, default=None, help="Process only first N videos")
    args = parser.parse_args()

    video_dir = Path(args.video_dir)
    RAW_KP_DIR.mkdir(parents=True, exist_ok=True)

    video_files = sorted([
        f for f in video_dir.iterdir()
        if f.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")
    ])

    if args.limit:
        video_files = video_files[:args.limit]

    print(f"Found {len(video_files)} videos in {video_dir}")
    successful = 0
    failed = 0

    for vf in tqdm(video_files, desc="Extracting keypoints"):
        out_path = RAW_KP_DIR / f"{vf.stem}.npy"
        if out_path.exists():
            successful += 1
            continue

        keypoints = extract_keypoints_from_video(vf)

        if keypoints.shape[0] == 0:
            failed += 1
            continue

        np.save(out_path, keypoints)
        successful += 1

    print(f"\nDone: {successful} successful, {failed} failed")
    print(f"Keypoints saved to {RAW_KP_DIR}")


if __name__ == "__main__":
    main()
