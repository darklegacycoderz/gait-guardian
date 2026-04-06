# Gait Guardian

**Parkinson's Disease Gait Analysis System using Deep Learning and Computer Vision**

Gait Guardian is a machine learning system that detects and classifies gait abnormalities from video recordings of the Timed Up and Go (TUG) test. It uses MediaPipe pose estimation combined with 6 different ML models to provide binary classification (Normal/Abnormal), severity grading (3 levels), and TUG phase segmentation.

---

## Features

- **6 Trained Models** -- BiLSTM, 1D-CNN, MLP, Random Forest, XGBoost, SVM
- **Video-Based Analysis** -- Upload a TUG test video and get instant predictions
- **TUG Phase Detection** -- Automatic segmentation into 5 gait phases (Sit-to-Stand, Walking Out, Turning, Walking Back, Turn-to-Sit)
- **Annotated Video Generation** -- Skeleton overlay with phase labels, prediction results, and frame counter
- **Confidence Calibration** -- Post-hoc calibration ensures reported confidence scores reflect actual accuracy
- **Dual Interface** -- Desktop GUI (Tkinter) and Web app (Flask)
- **Model Comparison** -- Run all 6 models side-by-side on any video

---

## Model Performance

| Model | Binary Acc | Binary F1 | AUC-ROC | Severity Acc | Severity F1 |
|-------|-----------|-----------|---------|-------------|-------------|
| **BiLSTM** | 87.7% | 80.0% | 96.7% | 57.1% | 54.9% |
| **1D-CNN** | 86.0% | 77.8% | 93.8% | **78.6%** | **72.5%** |
| **MLP** | **87.7%** | **81.1%** | 95.6% | 64.3% | 61.5% |
| **Random Forest** | 86.0% | 77.8% | 96.0% | 64.3% | 63.8% |
| **XGBoost** | 86.0% | 77.8% | **98.0%** | 71.4% | 71.3% |
| **SVM** | 80.7% | 70.3% | 91.8% | 71.4% | 71.3% |

Evaluated on a held-out test set (15% of 374 videos). Severity uses 3 merged classes: Normal, Mild-Moderate, Significant-Severe.

---

## Quick Start

### 1. Install Dependencies

```bash
cd gait_guardian
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
pip install flask             # For web app
```

### 2. Run the Desktop Demo

```bash
python demo.py
```

Browse for a TUG test video, select a model, and click **Analyze Gait**. You can also compare all 6 models or generate an annotated video with skeleton overlay.

### 3. Run the Web App

```bash
python app.py
```

Open `http://localhost:5000` in your browser. Drag and drop a video, select a model, and view predictions with phase segmentation.

### 4. Command-Line Prediction

```bash
# Single model
python -m src.predict --video path/to/video.mp4 --model BiLSTM

# Compare all models
python -m src.predict --video path/to/video.mp4 --model all
```

---

## Project Structure

```
gait_guardian/
├── app.py                    # Flask web application
├── demo.py                   # Tkinter desktop application
├── requirements.txt          # Python dependencies
│
├── src/                      # Core source code
│   ├── config.py             # Centralized configuration & paths
│   ├── extract_keypoints.py  # MediaPipe pose estimation (Step 1)
│   ├── preprocess.py         # Data normalization & splitting (Step 2)
│   ├── augment.py            # Data augmentation (jitter, time warp, scaling)
│   ├── dataset.py            # PyTorch dataset & dataloaders (Step 3)
│   ├── model.py              # BiLSTM architecture (Step 4)
│   ├── model_cnn.py          # 1D-CNN architecture
│   ├── model_mlp.py          # MLP architecture
│   ├── model_traditional.py  # Random Forest, XGBoost, SVM
│   ├── train.py              # Training pipeline with CV (Step 5)
│   ├── evaluate.py           # Evaluation & visualizations (Step 6)
│   ├── feature_engineering.py# Statistical features for traditional ML
│   ├── predict.py            # Inference on new videos
│   ├── phase_segmentation.py # TUG test phase detection (5 phases)
│   ├── video_annotator.py    # Annotated video generation
│   ├── calibrate.py          # Confidence calibration (Temperature Scaling / Isotonic Regression)
│   ├── hyperparameter_tuning.py # Optuna hyperparameter optimization
│   ├── compare_models.py     # Multi-model comparison
│   ├── ablation_study.py     # BiLSTM ablation analysis
│   └── ablation_all_models.py# Comprehensive ablation for all models
│
├── templates/                # Flask HTML templates
│   └── index.html
├── static/                   # Web assets (CSS, JS)
│   ├── css/style.css
│   └── js/app.js
│
├── data/                     # Input data
│   ├── label_parameters_abnormal.xlsx  # Gait parameters & labels
│   ├── yousuf_severity.xlsx            # Severity annotations
│   ├── keyPoints.json                  # Pre-extracted keypoints
│   └── processed/                      # Preprocessed .npy arrays
│
├── videos/                   # TUG test video recordings (374 videos)
├── models/                   # Trained model checkpoints
│   ├── BiLSTM_best.pt
│   ├── 1D-CNN_best.pt
│   ├── MLP_best.pt
│   ├── random_forest/
│   ├── xgboost/
│   ├── svm/
│   └── calibration/          # Saved calibrators (.pkl)
│
├── results/                  # Evaluation outputs & visualizations
│   ├── model_comparison.json
│   ├── calibration_summary.json
│   ├── cm_binary.png         # Confusion matrices
│   ├── roc_binary.png        # ROC curves
│   ├── calibration_curves.png# Reliability diagrams
│   └── ...
│
└── scripts/                  # Research & exploratory scripts
```

---

## Pipeline Overview

### Training Pipeline (already completed)

```
Videos (374 TUG tests)
  │
  ├── Step 1: extract_keypoints.py  ──→  17 COCO keypoints per frame (MediaPipe)
  ├── Step 2: preprocess.py         ──→  Normalize, resample to 130 frames, split data
  ├── Step 3: dataset.py            ──→  PyTorch dataloaders with augmentation
  ├── Step 4: model.py              ──→  Define model architectures
  ├── Step 5: train.py              ──→  Multi-task training (binary + severity)
  └── Step 6: evaluate.py           ──→  Metrics, confusion matrices, ROC curves
```

### Inference Pipeline (what runs when you use the app)

```
New Video  ──→  MediaPipe Pose  ──→  Normalize & Resample  ──→  Model Prediction
                                                                      │
                                                              ┌───────┴────────┐
                                                              │                │
                                                        Binary Result    Severity Result
                                                       (Normal/Abnormal)  (3 classes)
                                                              │
                                                     Confidence Calibration
                                                     (if calibrators exist)
```

---

## Architecture Details

### Feature Pipeline

- **Input**: Video frames (variable length)
- **Pose Estimation**: MediaPipe BlazePose (33 landmarks mapped to 17 COCO keypoints)
- **Normalization**: Centered at origin, scaled by bounding box
- **Temporal**: Resampled to fixed 130 frames via linear interpolation
- **Keypoint Features**: (130, 34) -- 17 joints x 2 coordinates (x, y)
- **Tabular Features**: 11 gait parameters (standing time, step length, cadence, velocity, etc.)
- **Statistical Features**: 340-dim vector (10 stats per keypoint channel) for MLP/traditional ML

### Models

| Model | Type | Input | Key Feature |
|-------|------|-------|-------------|
| BiLSTM | Deep Learning | Temporal (130x34) + Tabular (11) | Captures long-range temporal patterns |
| 1D-CNN | Deep Learning | Temporal (130x34) + Tabular (11) | Detects local motion patterns |
| MLP | Deep Learning | Statistical (340) + Tabular (11) | Neural network on handcrafted features |
| Random Forest | Traditional ML | Statistical (340) + Tabular (11) | Ensemble of decision trees |
| XGBoost | Traditional ML | Statistical (340) + Tabular (11) | Gradient boosted trees |
| SVM | Traditional ML | Statistical (340) + Tabular (11) | Kernel-based classifier |

### Severity Classes (3 merged from 5)

| Class | Label | Original Classes |
|-------|-------|-----------------|
| 0 | Normal | No assistance needed |
| 1 | Mild-Moderate | Minor/moderate assistance |
| 2 | Significant-Severe | Wall/person support needed |

---

## Confidence Calibration

Post-hoc calibration ensures model confidence reflects actual accuracy. Run once after training:

```bash
python -m src.calibrate
```

- **Temperature Scaling** for deep learning models (BiLSTM, 1D-CNN, MLP)
- **Isotonic Regression** for traditional ML models (RF, XGBoost, SVM)
- Saves calibrators to `models/calibration/` (persists across restarts)
- Generates reliability diagrams in `results/calibration_curves.png`

---

## Hyperparameter Tuning

Optuna-based hyperparameter optimization for all 6 models:

```bash
# Tune a single model (quick test)
python -m src.hyperparameter_tuning --model BiLSTM --trials 5

# Tune all models (full run)
python -m src.hyperparameter_tuning --all --trials 100
```

---

## Retraining Models

If you want to retrain from scratch:

```bash
# Step 1: Extract keypoints from videos
python -m src.extract_keypoints

# Step 2: Preprocess data
python -m src.preprocess

# Step 3-5: Train BiLSTM with 5-fold cross-validation
python -m src.train --cv

# Train all 6 models for comparison
python -m src.compare_models

# Step 6: Evaluate
python -m src.evaluate

# Calibrate confidence scores
python -m src.calibrate
```

---

## Requirements

- Python 3.8+
- PyTorch 2.0+
- MediaPipe 0.10+
- OpenCV 4.8+
- scikit-learn 1.3+
- XGBoost 1.7+
- Flask (for web app)
- Optuna 3.0+ (for hyperparameter tuning)

See `requirements.txt` for the full list.

---

## Dataset

The project uses 374 TUG (Timed Up and Go) test video recordings with:
- Binary labels: Normal (0) / Abnormal (1)
- Severity labels: 5 levels (0-4), merged to 3 classes
- 11 tabular gait parameters per video (standing time, step count, cadence, velocity, hip flexion, etc.)
- Train/Val/Test split: 70% / 15% / 15%

---

## Disclaimer

This is a **research tool** and is not intended for clinical diagnosis without professional medical oversight. Always consult a qualified healthcare professional for medical decisions.
