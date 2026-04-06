# Confidence Calibration Implementation Plan

## Goal
Add post-hoc confidence calibration so the model's reported probabilities reflect actual accuracy. Currently, raw sigmoid/softmax outputs can be overconfident (e.g., saying 95% confident but only correct 70% of the time). After calibration, a "90% confidence" prediction will actually be correct ~90% of the time.

## What We'll Build

### 1. New file: `src/calibrate.py` — Calibration Script
Runs once after training to fit calibration parameters using the **validation set**.

**What it does:**
- Loads each of the 6 models (BiLSTM, 1D-CNN, MLP, RF, XGBoost, SVM)
- Collects raw predictions on the validation split
- Fits **Temperature Scaling** (deep learning) and **Isotonic Regression** (traditional ML) to map raw probabilities → calibrated probabilities
- Saves calibration parameters to `models/calibration/` as `.pkl` files
- Generates **reliability diagrams** (calibration curves) as PNG images in `results/`
- Computes **Expected Calibration Error (ECE)** before & after calibration
- Prints a summary table of calibration improvement per model

**Calibration methods:**
- **Temperature Scaling** (for BiLSTM, 1D-CNN, MLP): Learns a single temperature parameter T that divides logits before softmax/sigmoid. Simple, effective, doesn't overfit.
- **Isotonic Regression** (for RF, XGBoost, SVM): Non-parametric monotonic function fitted on validation probabilities. Works well for tree-based models.

**Outputs:**
- `models/calibration/{model_name}_binary_calibrator.pkl`
- `models/calibration/{model_name}_severity_calibrator.pkl`
- `results/calibration_curves.png` (reliability diagrams)
- `results/calibration_summary.json` (ECE before/after per model)

### 2. Modify: `src/predict.py` — Apply Calibration at Inference
- Add `apply_calibration(model_name, bin_prob, sev_probs)` function
- Loads saved calibrators from `models/calibration/`
- Returns calibrated probabilities alongside raw ones
- Add `"calibrated": true/false` and `"calibrated_confidence"` fields to prediction result
- Falls back gracefully if calibration files don't exist (uses raw probs)

### 3. Modify: `app.py` — Show Calibration in Web UI
- Update `predict_with_model()` to include calibrated probabilities
- Pass calibration status to frontend

### 4. Modify: `demo.py` — Show Calibration in Desktop UI
- Show calibrated confidence below raw confidence (e.g., "Calibrated: 72.3%")
- Color-code: green if calibrated confidence is close to raw, yellow/orange if significantly different (indicates the model was overconfident)

### 5. Modify: `templates/index.html` + `static/js/app.js` — Frontend Display
- Show both raw and calibrated confidence
- Add a small "calibrated ✓" badge when calibration is available
- Tooltip explaining what calibration means

## Files Changed
1. **NEW** `src/calibrate.py` — main calibration script
2. **EDIT** `src/predict.py` — apply calibration during inference
3. **EDIT** `app.py` — pass calibrated results to web frontend
4. **EDIT** `demo.py` — show calibrated confidence in desktop GUI
5. **EDIT** `templates/index.html` — display calibrated confidence
6. **EDIT** `static/js/app.js` — handle calibration data in JS
7. **EDIT** `static/css/style.css` — style calibration badges

## Run Order
1. Train models (already done)
2. Run `python -m src.calibrate` (new — fits calibrators and generates plots)
3. Run `python demo.py` or `python app.py` (predictions now include calibrated confidence)
