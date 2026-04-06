"""
Gait Guardian - Master Pipeline Runner

Runs the full pipeline in sequence:
    1. Extract keypoints from videos (MediaPipe)
    2. Preprocess data (normalize, resample, merge labels)
    3. Train LSTM model
    4. Evaluate model and generate plots

Usage:
    python run_pipeline.py                  # Run full pipeline
    python run_pipeline.py --skip-extract   # Skip keypoint extraction (if already done)
    python run_pipeline.py --step extract   # Run only one step
    python run_pipeline.py --step preprocess
    python run_pipeline.py --step train
    python run_pipeline.py --step evaluate
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


STEPS = {
    "extract":    [sys.executable, "-m", "src.extract_keypoints"],
    "preprocess": [sys.executable, "-m", "src.preprocess"],
    "train":      [sys.executable, "-m", "src.train"],
    "evaluate":   [sys.executable, "-m", "src.evaluate"],
}


def run_step(name, cmd, extra_args=None):
    print(f"\n{'='*60}")
    print(f"  STEP: {name.upper()}")
    print(f"{'='*60}\n")

    full_cmd = cmd + (extra_args or [])
    start = time.time()
    result = subprocess.run(full_cmd, cwd=str(Path(__file__).parent))
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"\n[ERROR] Step '{name}' failed with return code {result.returncode}")
        sys.exit(1)

    print(f"\n[OK] Step '{name}' completed in {elapsed:.1f}s")
    return result


def main():
    parser = argparse.ArgumentParser(description="Gait Guardian Pipeline Runner")
    parser.add_argument("--step", type=str, choices=list(STEPS.keys()),
                        help="Run only a specific step")
    parser.add_argument("--skip-extract", action="store_true",
                        help="Skip keypoint extraction (use existing keyPoints.json)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of training epochs")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override learning rate")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override batch size")
    parser.add_argument("--cv", action="store_true", default=False,
                        help="Use 5-fold cross-validation for training")
    parser.add_argument("--no-cv", action="store_true", default=False,
                        help="Force standard split (no cross-validation)")
    parser.add_argument("--limit-videos", type=int, default=None,
                        help="Limit number of videos for extraction (for testing)")
    args = parser.parse_args()

    print("=" * 60)
    print("  GAIT GUARDIAN - Video Analytics Pipeline")
    print("  Parkinson's Disease Gait Assessment (TUG Test)")
    print("=" * 60)

    pipeline_start = time.time()

    if args.step:
        extra = []
        if args.step == "extract" and args.limit_videos:
            extra = ["--limit", str(args.limit_videos)]
        elif args.step == "train":
            if args.epochs:
                extra += ["--epochs", str(args.epochs)]
            if args.lr:
                extra += ["--lr", str(args.lr)]
            if args.batch_size:
                extra += ["--batch_size", str(args.batch_size)]
            if args.cv:
                extra += ["--cv"]
            if args.no_cv:
                extra += ["--no-cv"]
        run_step(args.step, STEPS[args.step], extra)
    else:
        # Full pipeline
        if not args.skip_extract:
            extract_extra = []
            if args.limit_videos:
                extract_extra = ["--limit", str(args.limit_videos)]
            run_step("extract", STEPS["extract"], extract_extra)
        else:
            print("\n[SKIP] Keypoint extraction skipped (--skip-extract)")

        run_step("preprocess", STEPS["preprocess"])

        train_extra = []
        if args.epochs:
            train_extra += ["--epochs", str(args.epochs)]
        if args.lr:
            train_extra += ["--lr", str(args.lr)]
        if args.batch_size:
            train_extra += ["--batch_size", str(args.batch_size)]
        if args.cv:
            train_extra += ["--cv"]
        if args.no_cv:
            train_extra += ["--no-cv"]
        run_step("train", STEPS["train"], train_extra)

        run_step("evaluate", STEPS["evaluate"])

    total_time = time.time() - pipeline_start
    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE - Total time: {total_time/60:.1f} minutes")
    print(f"{'='*60}")
    print(f"\nResults saved to: {Path(__file__).parent / 'results'}")
    print(f"Model saved to:   {Path(__file__).parent / 'models'}")


if __name__ == "__main__":
    main()
