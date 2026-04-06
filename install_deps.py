"""
Install all required dependencies into the venv.

Usage (from gait_guardian directory):
    python install_deps.py
"""

import subprocess
import sys

PACKAGES = [
    "torch",
    "torchvision",
    "mediapipe",
    "opencv-python",
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "tqdm",
    "openpyxl",
]


def main():
    print("Installing dependencies for Gait Guardian...\n")

    for pkg in PACKAGES:
        print(f"Installing {pkg}...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", pkg],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"  [WARN] Failed to install {pkg}: {result.stderr.strip()}")
        else:
            print(f"  [OK] {pkg}")

    print("\nAll dependencies installed.")
    print("You can now run: python run_pipeline.py")


if __name__ == "__main__":
    main()
