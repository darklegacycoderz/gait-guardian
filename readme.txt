1. PS C:\Users\Admin> cd C:\Users\Admin\Downloads\gait_guardian
2. PS C:\Users\Admin\Downloads\gait_guardian> .\venv\Scripts\activate or ..\venv\Scripts\Activate.ps1

3. > python scripts/severity_model.py (RF and LogReg)
4. > python scripts/xgboost_experiment.py (XGBoost)
5. > python scripts/severity_research_pipeline.py (class-weighted model, random forest regressor, SMOTE oversampling)

python scripts/17_analyze_video_demo.py videos\001_color.mp4 --mode both
python scripts/17_analyze_video_demo.py videos\001_color.mp4 --mode unsup
python scripts/17_analyze_video_demo.py videos\001_color.mp4 --mode sup
python scripts/26_dataset_aligned_demo.py 022_color