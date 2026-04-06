"""
TUG Test Phase Segmentation from keypoint sequences.

Detects 5 phases of the Timed Up and Go (TUG) test:
    P1: Sit-to-Stand  - Patient rises from chair
    P2: Walking Out    - Patient walks away from chair
    P3: Turning        - Patient turns around at the marker
    P4: Walking Back   - Patient walks back to the chair
    P5: Turn-to-Sit    - Patient turns and sits down

Detection uses heuristic rules on keypoint positions:
    - Hip vertical position (y-coord) for sit/stand detection
    - Hip horizontal velocity for walking detection
    - Shoulder angular velocity for turning detection

Usage:
    from src.phase_segmentation import segment_phases
    phases = segment_phases(keypoints, fps=30)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.ndimage import uniform_filter1d

from src.config import LABEL_ABNORMAL_XLSX, TABULAR_FEATURE_COLS


# ─── COCO-17 Joint Indices ───────────────────────────────────────────────────
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

# Phase labels and colors (BGR for OpenCV)
PHASE_NAMES = {
    1: "P1: Sit-to-Stand",
    2: "P2: Walking Out",
    3: "P3: Turning",
    4: "P4: Walking Back",
    5: "P5: Turn-to-Sit",
}

PHASE_COLORS_BGR = {
    1: (255, 165, 0),    # Orange
    2: (0, 200, 0),      # Green
    3: (0, 200, 255),    # Yellow
    4: (200, 0, 200),    # Purple
    5: (0, 0, 255),      # Red
}

PHASE_COLORS_RGB = {
    1: (0, 165, 255),
    2: (0, 200, 0),
    3: (255, 200, 0),
    4: (200, 0, 200),
    5: (255, 0, 0),
}


def _smooth(signal, window=15):
    """Smooth a 1D signal with uniform filter."""
    if len(signal) < window:
        return signal
    return uniform_filter1d(signal.astype(float), size=window)


def _hip_center(keypoints):
    """Get hip center (x, y) per frame. keypoints: (T, 17, 2)"""
    lh = keypoints[:, L_HIP]   # (T, 2)
    rh = keypoints[:, R_HIP]   # (T, 2)
    # Use midpoint; fall back to whichever is nonzero
    valid = (lh.sum(axis=1) != 0) & (rh.sum(axis=1) != 0)
    center = np.where(valid[:, None], (lh + rh) / 2,
                      np.where((lh.sum(axis=1) != 0)[:, None], lh, rh))
    return center  # (T, 2)


def _shoulder_center(keypoints):
    """Get shoulder center (x, y) per frame."""
    ls = keypoints[:, L_SHOULDER]
    rs = keypoints[:, R_SHOULDER]
    valid = (ls.sum(axis=1) != 0) & (rs.sum(axis=1) != 0)
    center = np.where(valid[:, None], (ls + rs) / 2,
                      np.where((ls.sum(axis=1) != 0)[:, None], ls, rs))
    return center


def _shoulder_width(keypoints):
    """Get shoulder width per frame (proxy for body orientation)."""
    ls = keypoints[:, L_SHOULDER]
    rs = keypoints[:, R_SHOULDER]
    width = np.sqrt(np.sum((ls - rs) ** 2, axis=1))
    return width


def segment_phases(keypoints, fps=30.0, video_name=None):
    """Segment a TUG test video into 5 phases using keypoint heuristics.

    Args:
        keypoints: (T, 17, 2) raw keypoint positions per frame
        fps: video frame rate
        video_name: optional video filename to lookup Excel timing data

    Returns:
        phases: (T,) array of phase labels 1-5 per frame
        phase_info: list of dicts with phase start/end/duration
    """
    T = keypoints.shape[0]
    if T < 10:
        return np.ones(T, dtype=int), []

    # ─── Extract signals ─────────────────────────────────────────────────
    hip = _hip_center(keypoints)          # (T, 2)
    shoulder = _shoulder_center(keypoints) # (T, 2)

    hip_y = _smooth(hip[:, 1], window=21)         # Vertical position (y increases downward)
    hip_x = _smooth(hip[:, 0], window=21)         # Horizontal position
    sh_width = _smooth(_shoulder_width(keypoints), window=21)  # Shoulder width (orientation proxy)

    # Velocities (frame-to-frame)
    hip_x_vel = np.gradient(hip_x)                 # Horizontal velocity
    hip_y_vel = np.gradient(hip_y)                 # Vertical velocity
    hip_speed = _smooth(np.abs(hip_x_vel), window=15)  # Horizontal speed (absolute)
    hip_y_speed = _smooth(np.abs(hip_y_vel), window=15)

    # Shoulder width change rate (turning indicator)
    sh_width_vel = np.abs(np.gradient(sh_width))
    sh_width_vel = _smooth(sh_width_vel, window=21)

    # ─── Detect key events ───────────────────────────────────────────────

    # 1. Sitting vs Standing: Use hip_y
    #    When sitting, hips are lower (higher y value in image coordinates)
    #    Standing causes hip_y to decrease
    hip_y_range = hip_y.max() - hip_y.min()
    if hip_y_range < 1:
        # No significant vertical movement, treat as all walking
        return np.full(T, 2, dtype=int), []

    # Threshold: person is "sitting" when hip_y > threshold
    sit_threshold = hip_y.min() + 0.65 * hip_y_range

    is_sitting = hip_y > sit_threshold

    # 2. Find sit-to-stand transition (P1 end)
    #    First time hip_y drops below sit_threshold and stays there
    #    Must start from a sitting position; if already standing at frame 0,
    #    use a minimum P1 duration of a few frames.
    stand_frame = None
    if is_sitting[0]:
        # Normal case: person starts sitting, find when they stand up
        for i in range(T):
            if not is_sitting[i]:
                check_end = min(i + int(0.5 * fps), T)
                if not is_sitting[i:check_end].any():
                    stand_frame = i
                    break
    if stand_frame is None:
        # Person might not be detected as sitting at frame 0 (threshold issue)
        # or stands immediately. Look for the first significant upward hip movement.
        hip_y_vel_smooth = _smooth(hip_y_vel, window=21)
        # Find first large upward movement (negative velocity = hip going up in image coords)
        upward = hip_y_vel_smooth < -np.std(hip_y_vel_smooth) * 0.5
        found = False
        for i in range(min(int(3.0 * fps), T)):
            if upward[i]:
                # Find when the upward movement ends (person is now standing)
                for j in range(i, min(i + int(3.0 * fps), T)):
                    if not upward[j] and not is_sitting[j]:
                        stand_frame = j
                        found = True
                        break
                if found:
                    break
        if stand_frame is None:
            # Ultimate fallback: assume P1 is first 10% of video
            stand_frame = max(int(T * 0.10), int(1.0 * fps))

    # Ensure stand_frame is at least a few frames in
    stand_frame = max(stand_frame, min(int(0.3 * fps), T // 10))

    # 3. Find turn-to-sit start (P5 start)
    #    Last time hip_y rises back above sit_threshold (person starts sitting down)
    sit_frame = None
    if is_sitting[-1]:
        # Normal case: person ends sitting, find when they start sitting down
        for i in range(T - 1, stand_frame, -1):
            if not is_sitting[i]:
                check_start = max(i - int(0.5 * fps), 0)
                if not is_sitting[check_start:i].any():
                    sit_frame = i
                    break
    if sit_frame is None:
        # Person might not be detected as sitting at end (threshold issue)
        # Look for last significant downward hip movement (positive velocity = sitting down)
        hip_y_vel_smooth = _smooth(hip_y_vel, window=21)
        downward = hip_y_vel_smooth > np.std(hip_y_vel_smooth) * 0.5
        for i in range(T - 1, max(stand_frame, T // 2), -1):
            if downward[i]:
                # Find the start of this downward movement
                for j in range(i, max(stand_frame, T // 2), -1):
                    if not downward[j]:
                        sit_frame = j
                        break
                if sit_frame is not None:
                    break
        if sit_frame is None:
            # Fallback: assume P5 is last 10% of video
            sit_frame = min(T - int(T * 0.10), T - int(1.0 * fps))

    # Ensure sit_frame leaves room for P5
    sit_frame = min(sit_frame, T - max(int(0.3 * fps), T // 20))

    # 4. Find turning points using shoulder width changes and horizontal velocity reversal
    #    Walking phase: high horizontal speed
    #    Turning phase: low horizontal speed + shoulder width changing

    walk_region = slice(stand_frame, sit_frame)
    walk_T = sit_frame - stand_frame

    if walk_T < 10:
        # Very short walking segment
        phases = np.ones(T, dtype=int)
        phases[:stand_frame] = 1
        phases[stand_frame:sit_frame] = 2
        phases[sit_frame:] = 5
        return phases, _build_phase_info(phases, fps)

    # Find the turnaround point: where horizontal direction reverses
    # Smooth hip_x in the walking region
    walk_hip_x = hip_x[stand_frame:sit_frame]
    walk_hip_x_vel = np.gradient(walk_hip_x)
    walk_hip_x_vel_smooth = _smooth(walk_hip_x_vel, window=31)

    # Find direction changes (zero crossings of smoothed velocity)
    sign = np.sign(walk_hip_x_vel_smooth)
    sign_changes = np.where(np.diff(sign) != 0)[0]

    # Also find the frame where horizontal position is furthest from start
    start_x = walk_hip_x[0]
    distances = np.abs(walk_hip_x - start_x)
    farthest_frame = np.argmax(distances)

    if len(sign_changes) >= 1:
        # Find the sign change closest to the farthest point (main turn)
        main_turn_idx = sign_changes[np.argmin(np.abs(sign_changes - farthest_frame))]
    else:
        main_turn_idx = farthest_frame

    # Convert to absolute frame index
    turn_center = stand_frame + main_turn_idx

    # 5. Estimate turning duration
    #    Use shoulder width velocity spike around the turn center
    turn_region_start = max(stand_frame, turn_center - int(2.0 * fps))
    turn_region_end = min(sit_frame, turn_center + int(2.0 * fps))

    # Look for elevated shoulder width change rate
    sh_vel_region = sh_width_vel[turn_region_start:turn_region_end]
    if len(sh_vel_region) > 0:
        sh_vel_threshold = np.percentile(sh_vel_region, 60)

        # Find contiguous region above threshold around turn center
        above = sh_width_vel > sh_vel_threshold
        # Expand from turn_center
        turn_start = turn_center
        turn_end = turn_center

        for i in range(turn_center, turn_region_start, -1):
            if above[i] or hip_speed[i] < np.percentile(hip_speed[stand_frame:sit_frame], 40):
                turn_start = i
            else:
                break

        for i in range(turn_center, turn_region_end):
            if above[i] or hip_speed[i] < np.percentile(hip_speed[stand_frame:sit_frame], 40):
                turn_end = i
            else:
                break

        # Enforce minimum turn duration of 0.5s
        min_turn_frames = int(0.5 * fps)
        if turn_end - turn_start < min_turn_frames:
            half = min_turn_frames // 2
            turn_start = max(stand_frame + 5, turn_center - half)
            turn_end = min(sit_frame - 5, turn_center + half)
    else:
        # Fallback: estimate turn as 1 second around center
        half_turn = int(0.5 * fps)
        turn_start = max(stand_frame + 5, turn_center - half_turn)
        turn_end = min(sit_frame - 5, turn_center + half_turn)

    # ─── Try to use Excel timing data to refine ──────────────────────────
    if video_name:
        excel_timing = _lookup_timing(video_name)
        if excel_timing:
            stand_time = excel_timing.get("Standing up time(s)")
            turn_time = excel_timing.get("Turning time(s)")

            if stand_time and stand_time > 0:
                # Refine P1 end using standing up time from Excel
                excel_stand_frame = int(stand_time * fps)
                # Use whichever is more reasonable
                if excel_stand_frame < T * 0.3:
                    stand_frame = excel_stand_frame

            if turn_time and turn_time > 0:
                # Refine turn duration using Excel
                excel_turn_frames = int(turn_time * fps)
                half = excel_turn_frames // 2
                turn_start = max(stand_frame + 5, turn_center - half)
                turn_end = min(sit_frame - 5, turn_center + half)

    # ─── Assign phases ───────────────────────────────────────────────────
    phases = np.zeros(T, dtype=int)

    # P1: Sit-to-Stand (frame 0 to stand_frame)
    phases[:stand_frame] = 1

    # P2: Walking Out (stand_frame to turn_start)
    phases[stand_frame:turn_start] = 2

    # P3: Turning (turn_start to turn_end)
    phases[turn_start:turn_end] = 3

    # P4: Walking Back (turn_end to sit_frame)
    phases[turn_end:sit_frame] = 4

    # P5: Turn-to-Sit (sit_frame to end)
    phases[sit_frame:] = 5

    # Handle any remaining zeros (shouldn't happen, but safety)
    phases[phases == 0] = 2

    phase_info = _build_phase_info(phases, fps)
    return phases, phase_info


def _lookup_timing(video_name):
    """Look up timing data from Excel for phase refinement."""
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

        timing = {}
        for col in ["Standing up time(s)", "Turning time(s)"]:
            val = row.iloc[0].get(col, None)
            if pd.notna(val):
                timing[col] = float(val)

        return timing if timing else None

    except Exception:
        return None


def _build_phase_info(phases, fps):
    """Build phase info dicts from phase labels array."""
    info = []
    current_phase = phases[0]
    start_frame = 0

    for i in range(1, len(phases)):
        if phases[i] != current_phase:
            duration_frames = i - start_frame
            info.append({
                "phase": int(current_phase),
                "name": PHASE_NAMES.get(current_phase, f"P{current_phase}"),
                "start_frame": start_frame,
                "end_frame": i - 1,
                "duration_frames": duration_frames,
                "duration_sec": round(duration_frames / fps, 2),
            })
            current_phase = phases[i]
            start_frame = i

    # Last phase
    duration_frames = len(phases) - start_frame
    info.append({
        "phase": int(current_phase),
        "name": PHASE_NAMES.get(current_phase, f"P{current_phase}"),
        "start_frame": start_frame,
        "end_frame": len(phases) - 1,
        "duration_frames": duration_frames,
        "duration_sec": round(duration_frames / fps, 2),
    })

    return info


if __name__ == "__main__":
    # Quick test
    import sys
    from src.extract_keypoints import extract_keypoints_from_video

    video_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("videos/001_color.mp4")
    print(f"Segmenting: {video_path}")

    kp = extract_keypoints_from_video(video_path)
    print(f"Frames: {kp.shape[0]}")

    phases, info = segment_phases(kp, fps=30.0, video_name=video_path.name)

    print(f"\nPhase Segmentation:")
    for p in info:
        print(f"  {p['name']:20s} | Frames {p['start_frame']:>4d}-{p['end_frame']:>4d} | {p['duration_sec']:.2f}s")
