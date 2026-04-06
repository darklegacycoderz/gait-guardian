import os
from pathlib import Path

# ─── Project Paths ───────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
VIDEO_DIR = BASE_DIR / "videos"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Data files
KEYPOINTS_JSON = DATA_DIR / "keyPoints.json"
LABEL_ABNORMAL_XLSX = DATA_DIR / "label_parameters_abnormal.xlsx"
SEVERITY_XLSX = DATA_DIR / "yousuf_severity.xlsx"

# Processed data files
KEYPOINTS_NPY = PROCESSED_DIR / "X_keypoints.npy"
TABULAR_NPY = PROCESSED_DIR / "X_tabular.npy"
BINARY_LABELS_NPY = PROCESSED_DIR / "y_binary.npy"
SEVERITY_LABELS_NPY = PROCESSED_DIR / "y_severity.npy"
VIDEO_IDS_NPY = PROCESSED_DIR / "video_ids.npy"
SPLIT_INDICES_NPY = PROCESSED_DIR / "split_indices.npz"

# Create directories
for d in [PROCESSED_DIR, MODEL_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── MediaPipe Keypoint Mapping ──────────────────────────────────────────────
# MediaPipe BlazePose has 33 landmarks. We map to 17 standard keypoints
# matching the COCO format used in keyPoints.json.
# Index: MediaPipe landmark index → COCO-17 joint
MEDIAPIPE_TO_COCO17 = {
    0: 0,    # nose
    11: 5,   # left_shoulder
    12: 6,   # right_shoulder
    13: 7,   # left_elbow
    14: 8,   # right_elbow
    15: 9,   # left_wrist
    16: 10,  # right_wrist
    23: 11,  # left_hip
    24: 12,  # right_hip
    25: 13,  # left_knee
    26: 14,  # right_knee
    27: 15,  # left_ankle
    28: 16,  # right_ankle
    7: 1,    # left_ear (proxy for left_eye)
    8: 2,    # right_ear (proxy for right_eye)
    3: 3,    # left_eye_outer (proxy for left_ear)
    6: 4,    # right_eye_outer (proxy for right_ear)
}

NUM_KEYPOINTS = 17
KEYPOINT_DIM = 2  # x, y

# ─── Sequence Parameters ────────────────────────────────────────────────────
SEQUENCE_LENGTH = 130  # Fixed temporal length after resampling

# ─── Tabular Feature Columns ────────────────────────────────────────────────
TABULAR_FEATURE_COLS = [
    "Standing up time(s)",
    "Turning time(s)",
    "Steps before turning",
    "Steps after turning",
    "Step length(m)",
    "Cadence(steps/s)",
    "Velocity(m/s)",
    "Right stance time(s)",
    "Left stance time(s)",
    "Right hip flexion(tan)",
    "Left hip flexion(tan)",
]
NUM_TABULAR_FEATURES = len(TABULAR_FEATURE_COLS)

# ─── Model Hyperparameters ──────────────────────────────────────────────────
HIDDEN_SIZE = 128
NUM_LSTM_LAYERS = 2
DROPOUT = 0.3
BIDIRECTIONAL = True

# ─── Training Hyperparameters ───────────────────────────────────────────────
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
NUM_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15
SEVERITY_LOSS_WEIGHT = 1.0  # alpha for multi-task loss

# ─── Data Split ─────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# ─── Severity Classes ───────────────────────────────────────────────────────
# Merged from 5 → 3 classes for better performance with limited data:
#   Original 0       → 0 (Normal)
#   Original 1, 2    → 1 (Mild-Moderate)
#   Original 3, 4    → 2 (Significant-Severe)
NUM_SEVERITY_CLASSES = 3
SEVERITY_LABELS = ["Normal (0)", "Mild-Moderate (1)", "Significant-Severe (2)"]

# Mapping from original 5-class to merged 3-class
SEVERITY_REMAP = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, -1: -1}

# ─── Data Augmentation ─────────────────────────────────────────────────────
AUGMENTATION_ENABLED = True
AUGMENT_FACTOR = 3          # How many augmented copies per original sample
JITTER_STD = 0.02           # Gaussian noise std for keypoint jittering
TIME_WARP_SIGMA = 0.2       # Strength of temporal warping
SCALE_RANGE = (0.9, 1.1)    # Random scaling range

# ─── Cross-Validation ─────────────────────────────────────────────────────
USE_CROSS_VALIDATION = True
NUM_CV_FOLDS = 5
