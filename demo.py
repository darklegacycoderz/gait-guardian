"""
Gait Guardian - Desktop Demo Application

A simple tkinter GUI for predicting Parkinson's gait from video files.
Select a video, choose a model, and see instant predictions.

Usage:
    python demo.py
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import json
import os
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.patches as mpatches
import numpy as np

from src.predict import preprocess_video, predict_single, AVAILABLE_MODELS
from src.config import RESULTS_DIR, DATA_DIR, LABEL_ABNORMAL_XLSX
from src.video_annotator import generate_annotated_video
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════════════
# Color Scheme
# ═══════════════════════════════════════════════════════════════════════════════
COLORS = {
    "bg": "#f0f2f5",
    "card": "#ffffff",
    "primary": "#1565C0",
    "primary_dark": "#0D47A1",
    "success": "#2E7D32",
    "warning": "#F57F17",
    "danger": "#C62828",
    "text": "#1a1a2e",
    "text_sec": "#5a5a7a",
    "border": "#e0e0e0",
    "sev_0": "#4CAF50",
    "sev_1": "#FF9800",
    "sev_2": "#F44336",
}

MODEL_COLORS = {
    "BiLSTM": "#2196F3",
    "1D-CNN": "#FF5722",
    "MLP": "#4CAF50",
    "random_forest": "#FF9800",
    "xgboost": "#9C27B0",
    "svm": "#795548",
}

MODEL_DESCRIPTIONS = {
    "BiLSTM": "Best Binary F1 (85%) - Temporal deep learning",
    "1D-CNN": "Best AUC-ROC (99%) - Local pattern detection",
    "MLP": "Best Overall Balance - Neural network on features",
    "random_forest": "Fast & Balanced - Ensemble of decision trees",
    "xgboost": "Strong AUC (98%) - Gradient boosted trees",
    "svm": "Fastest (0.1s) - Kernel-based classifier",
}

def lookup_gt_labels(video_name):
    """Look up ground truth binary label from label_parameters_abnormal.xlsx."""
    try:
        if not LABEL_ABNORMAL_XLSX.exists():
            return None

        video_id = Path(video_name).stem.split("_color")[0].replace(".mp4", "").zfill(3)
        df = pd.read_excel(LABEL_ABNORMAL_XLSX, sheet_name="Machine automatic")
        df["_vid"] = df["NO."].astype(str).str.replace("_color.json", "", regex=False).str.zfill(3)
        row = df[df["_vid"] == video_id]
        if row.empty:
            return None
        row = row.iloc[0]

        binary = int(row["Gait abnormal(golden)"]) if pd.notna(row.get("Gait abnormal(golden)")) else None
        if binary is None:
            return None

        return {
            "binary": binary,
            "binary_label": "Abnormal" if binary == 1 else "Normal",
        }
    except Exception:
        return None


class GaitGuardianApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Gait Guardian - Parkinson's Gait Analysis")
        self.root.geometry("900x800")
        self.root.configure(bg=COLORS["bg"])
        self.root.resizable(True, True)

        self.selected_file = None
        self.preprocessed = None
        self.is_processing = False

        self.build_ui()

    def build_ui(self):
        # ─── Header ──────────────────────────────────────────────────────
        header = tk.Frame(self.root, bg=COLORS["primary_dark"], height=70)
        header.pack(fill="x")
        header.pack_propagate(False)

        title_frame = tk.Frame(header, bg=COLORS["primary_dark"])
        title_frame.pack(pady=12)

        tk.Label(title_frame, text="Gait Guardian",
                 font=("Segoe UI", 18, "bold"), fg="white",
                 bg=COLORS["primary_dark"]).pack()
        tk.Label(title_frame, text="Parkinson's Disease Gait Analysis System",
                 font=("Segoe UI", 9), fg="#bbdefb",
                 bg=COLORS["primary_dark"]).pack()

        # ─── Main Content (scrollable) ───────────────────────────────────
        main_frame = tk.Frame(self.root, bg=COLORS["bg"])
        main_frame.pack(fill="both", expand=True, padx=20, pady=15)

        # ─── Upload Section ──────────────────────────────────────────────
        upload_card = self.create_card(main_frame, "Upload Video")

        file_frame = tk.Frame(upload_card, bg=COLORS["card"])
        file_frame.pack(fill="x", pady=(0, 10))

        self.file_label = tk.Label(file_frame, text="No video selected",
                                   font=("Segoe UI", 10), fg=COLORS["text_sec"],
                                   bg=COLORS["card"], anchor="w")
        self.file_label.pack(side="left", fill="x", expand=True)

        browse_btn = tk.Button(file_frame, text="Browse...",
                               font=("Segoe UI", 10, "bold"),
                               bg=COLORS["primary"], fg="white",
                               activebackground=COLORS["primary_dark"],
                               activeforeground="white",
                               relief="flat", padx=20, pady=6,
                               cursor="hand2",
                               command=self.browse_file)
        browse_btn.pack(side="right")

        # ─── Model Selection ─────────────────────────────────────────────
        model_card = self.create_card(main_frame, "Select Model")

        self.model_var = tk.StringVar(value="BiLSTM")

        model_grid = tk.Frame(model_card, bg=COLORS["card"])
        model_grid.pack(fill="x")

        for i, model_name in enumerate(AVAILABLE_MODELS):
            row = i // 3
            col = i % 3

            frame = tk.Frame(model_grid, bg=COLORS["card"], padx=5, pady=3)
            frame.grid(row=row, column=col, sticky="ew", padx=3, pady=3)
            model_grid.columnconfigure(col, weight=1)

            rb = tk.Radiobutton(
                frame, text=model_name,
                variable=self.model_var, value=model_name,
                font=("Segoe UI", 10, "bold"),
                bg=COLORS["card"],
                activebackground=COLORS["card"],
                selectcolor=COLORS["card"],
                anchor="w",
            )
            rb.pack(anchor="w")

            desc = tk.Label(frame, text=MODEL_DESCRIPTIONS[model_name],
                           font=("Segoe UI", 8), fg=COLORS["text_sec"],
                           bg=COLORS["card"], anchor="w", wraplength=250)
            desc.pack(anchor="w", padx=(20, 0))

        # ─── Action Buttons ──────────────────────────────────────────────
        btn_frame = tk.Frame(main_frame, bg=COLORS["bg"])
        btn_frame.pack(fill="x", pady=(10, 5))

        self.predict_btn = tk.Button(
            btn_frame, text="Analyze Gait",
            font=("Segoe UI", 12, "bold"),
            bg=COLORS["primary"], fg="white",
            activebackground=COLORS["primary_dark"],
            activeforeground="white",
            relief="flat", padx=30, pady=10,
            cursor="hand2", state="disabled",
            command=self.run_prediction,
        )
        self.predict_btn.pack(side="left", expand=True, fill="x", padx=(0, 5))

        self.compare_btn = tk.Button(
            btn_frame, text="Compare All Models",
            font=("Segoe UI", 12, "bold"),
            bg="#f5f5f5", fg=COLORS["text"],
            activebackground="#e0e0e0",
            relief="flat", padx=30, pady=10,
            cursor="hand2", state="disabled",
            command=self.run_comparison,
        )
        self.compare_btn.pack(side="right", expand=True, fill="x", padx=(5, 0))

        # Annotated Video Button
        btn_frame2 = tk.Frame(main_frame, bg=COLORS["bg"])
        btn_frame2.pack(fill="x", pady=(5, 5))

        self.annotate_btn = tk.Button(
            btn_frame2, text="\u25B6 Generate Annotated Video (Skeleton + Phase Detection)",
            font=("Segoe UI", 11, "bold"),
            bg="#7B1FA2", fg="white",
            activebackground="#6A1B9A",
            activeforeground="white",
            relief="flat", padx=20, pady=10,
            cursor="hand2", state="disabled",
            command=self.run_annotated_video,
        )
        self.annotate_btn.pack(fill="x")

        # ─── Status Bar ──────────────────────────────────────────────────
        self.status_label = tk.Label(main_frame, text="Ready - Select a video to begin",
                                     font=("Segoe UI", 9), fg=COLORS["text_sec"],
                                     bg=COLORS["bg"], anchor="w")
        self.status_label.pack(fill="x", pady=(5, 10))

        # ─── Progress Bar ────────────────────────────────────────────────
        self.progress = ttk.Progressbar(main_frame, mode="indeterminate", length=300)

        # ─── Results Section (scrollable) ─────────────────────────────────
        results_container = tk.Frame(main_frame, bg=COLORS["bg"])
        results_container.pack(fill="both", expand=True)

        self.results_canvas = tk.Canvas(results_container, bg=COLORS["bg"],
                                        highlightthickness=0)
        results_scrollbar = ttk.Scrollbar(results_container, orient="vertical",
                                          command=self.results_canvas.yview)
        self.results_frame = tk.Frame(self.results_canvas, bg=COLORS["bg"])

        self.results_frame.bind("<Configure>",
            lambda e: self.results_canvas.configure(scrollregion=self.results_canvas.bbox("all")))
        self._results_window_id = self.results_canvas.create_window(
            (0, 0), window=self.results_frame, anchor="nw", tags=("results_win",))
        self.results_canvas.configure(yscrollcommand=results_scrollbar.set)

        self.results_canvas.pack(side="left", fill="both", expand=True)
        results_scrollbar.pack(side="right", fill="y")

        # Keep inner frame width synced with canvas
        def _on_canvas_resize(event):
            self.results_canvas.itemconfigure(self._results_window_id, width=event.width)
        self.results_canvas.bind("<Configure>", _on_canvas_resize)

        # Mouse wheel scrolling
        def _on_mousewheel(event):
            self.results_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        self.results_canvas.bind_all("<MouseWheel>", _on_mousewheel)

    def create_card(self, parent, title):
        """Create a styled card with a title."""
        card = tk.Frame(parent, bg=COLORS["card"], relief="flat",
                       highlightbackground=COLORS["border"],
                       highlightthickness=1)
        card.pack(fill="x", pady=(0, 10))

        inner = tk.Frame(card, bg=COLORS["card"], padx=15, pady=12)
        inner.pack(fill="x")

        tk.Label(inner, text=title, font=("Segoe UI", 12, "bold"),
                fg=COLORS["text"], bg=COLORS["card"], anchor="w").pack(fill="x")

        ttk.Separator(inner).pack(fill="x", pady=(8, 8))
        return inner

    def browse_file(self):
        """Open file dialog to select a video."""
        filetypes = [
            ("Video files", "*.mp4 *.avi *.mov *.mkv"),
            ("All files", "*.*"),
        ]
        path = filedialog.askopenfilename(
            title="Select TUG Test Video",
            filetypes=filetypes,
        )
        if path:
            self.selected_file = path
            name = Path(path).name
            size_mb = Path(path).stat().st_size / (1024 * 1024)
            self.file_label.config(
                text=f"{name}  ({size_mb:.1f} MB)",
                fg=COLORS["success"],
                font=("Segoe UI", 10, "bold"),
            )
            self.predict_btn.config(state="normal")
            self.compare_btn.config(state="normal")
            self.annotate_btn.config(state="normal")
            self.status_label.config(text=f"Video selected: {name}")
            self.preprocessed = None  # Reset preprocessing cache

    def set_processing(self, is_processing, text="Processing..."):
        """Toggle processing state."""
        self.is_processing = is_processing
        if is_processing:
            self.predict_btn.config(state="disabled")
            self.compare_btn.config(state="disabled")
            self.annotate_btn.config(state="disabled")
            self.status_label.config(text=text, fg=COLORS["primary"])
            self.progress.pack(fill="x", pady=(0, 10))
            self.progress.start(10)
        else:
            self.predict_btn.config(state="normal")
            self.compare_btn.config(state="normal")
            self.annotate_btn.config(state="normal")
            self.progress.stop()
            self.progress.pack_forget()

    def run_prediction(self):
        """Run prediction in background thread."""
        if self.is_processing or not self.selected_file:
            return

        model_name = self.model_var.get()
        self.set_processing(True, f"Analyzing with {model_name}...")

        def worker():
            try:
                # Preprocess once, cache for reuse
                if self.preprocessed is None:
                    self.root.after(0, lambda: self.status_label.config(
                        text="Extracting keypoints with MediaPipe..."))
                    self.preprocessed = preprocess_video(self.selected_file)

                if self.preprocessed is None:
                    self.root.after(0, lambda: messagebox.showerror(
                        "Error", "No pose detected in video.\nEnsure the person is fully visible."))
                    self.root.after(0, lambda: self.set_processing(False))
                    return

                self.root.after(0, lambda: self.status_label.config(
                    text=f"Running {model_name} prediction..."))

                result = predict_single(model_name, self.preprocessed)

                # Save result
                out_path = RESULTS_DIR / f"prediction_{Path(self.selected_file).stem}_{model_name}.json"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with open(out_path, "w") as f:
                    json.dump(result, f, indent=2)

                self.root.after(0, lambda: self.display_single_result(result))
                self.root.after(0, lambda: self.set_processing(False))
                self.root.after(0, lambda: self.status_label.config(
                    text=f"Done! Results saved to {out_path.name}", fg=COLORS["success"]))

            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
                self.root.after(0, lambda: self.set_processing(False))
                self.root.after(0, lambda: self.status_label.config(
                    text=f"Error: {e}", fg=COLORS["danger"]))

        threading.Thread(target=worker, daemon=True).start()

    def run_comparison(self):
        """Run all 6 models in background thread."""
        if self.is_processing or not self.selected_file:
            return

        self.set_processing(True, "Running all 6 models...")

        def worker():
            try:
                if self.preprocessed is None:
                    self.root.after(0, lambda: self.status_label.config(
                        text="Extracting keypoints with MediaPipe..."))
                    self.preprocessed = preprocess_video(self.selected_file)

                if self.preprocessed is None:
                    self.root.after(0, lambda: messagebox.showerror(
                        "Error", "No pose detected in video."))
                    self.root.after(0, lambda: self.set_processing(False))
                    return

                results = []
                for i, model_name in enumerate(AVAILABLE_MODELS):
                    self.root.after(0, lambda m=model_name, idx=i: self.status_label.config(
                        text=f"Running {m}... ({idx+1}/{len(AVAILABLE_MODELS)})"))
                    try:
                        result = predict_single(model_name, self.preprocessed)
                        results.append(result)
                    except Exception as e:
                        results.append({"model": model_name, "error": str(e)})

                # Save
                out_path = RESULTS_DIR / f"prediction_{Path(self.selected_file).stem}_all.json"
                with open(out_path, "w") as f:
                    json.dump(results, f, indent=2)

                self.root.after(0, lambda: self.display_comparison(results))
                self.root.after(0, lambda: self.set_processing(False))
                self.root.after(0, lambda: self.status_label.config(
                    text=f"All 6 models done! Saved to {out_path.name}", fg=COLORS["success"]))

            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
                self.root.after(0, lambda: self.set_processing(False))

        threading.Thread(target=worker, daemon=True).start()

    def clear_results(self):
        """Clear the results frame."""
        for widget in self.results_frame.winfo_children():
            widget.destroy()
        self.results_canvas.yview_moveto(0)

    def display_single_result(self, result):
        """Display a single model's prediction."""
        self.clear_results()

        # Title
        title_frame = tk.Frame(self.results_frame, bg=COLORS["bg"])
        title_frame.pack(fill="x", pady=(0, 8))

        tk.Label(title_frame, text="Prediction Results",
                font=("Segoe UI", 14, "bold"), fg=COLORS["text"],
                bg=COLORS["bg"]).pack(side="left")

        model_color = MODEL_COLORS.get(result["model"], "#999")
        tk.Label(title_frame, text=f"  {result['model']}",
                font=("Segoe UI", 12, "bold"), fg=model_color,
                bg=COLORS["bg"]).pack(side="left")

        tk.Label(title_frame, text=f"  ({result['inference_time_ms']}ms)",
                font=("Segoe UI", 9), fg=COLORS["text_sec"],
                bg=COLORS["bg"]).pack(side="left")

        # Result cards
        cards_frame = tk.Frame(self.results_frame, bg=COLORS["bg"])
        cards_frame.pack(fill="x")

        # Binary Result
        is_abnormal = result["binary_prediction"]["label"] == "Abnormal"
        bin_color = COLORS["danger"] if is_abnormal else COLORS["success"]

        bin_card = tk.Frame(cards_frame, bg=COLORS["card"],
                           highlightbackground=bin_color, highlightthickness=2)
        bin_card.pack(side="left", expand=True, fill="both", padx=(0, 5))

        bin_inner = tk.Frame(bin_card, bg=COLORS["card"], padx=15, pady=12)
        bin_inner.pack(fill="both")

        tk.Label(bin_inner, text="GAIT STATUS",
                font=("Segoe UI", 8, "bold"), fg=COLORS["text_sec"],
                bg=COLORS["card"]).pack()
        tk.Label(bin_inner, text=result["binary_prediction"]["label"],
                font=("Segoe UI", 22, "bold"), fg=bin_color,
                bg=COLORS["card"]).pack(pady=5)
        tk.Label(bin_inner, text=f"Confidence: {result['binary_prediction']['confidence']:.1%}",
                font=("Segoe UI", 10), fg=COLORS["text_sec"],
                bg=COLORS["card"]).pack()

        # Show calibrated confidence if available
        if result.get("is_calibrated"):
            cal_conf = result['binary_prediction'].get('calibrated_confidence', 0)
            tk.Label(bin_inner, text=f"Calibrated: {cal_conf:.1%} ✓",
                    font=("Segoe UI", 9, "bold"), fg="#7B1FA2",
                    bg=COLORS["card"]).pack()

        # Severity Result
        sev_class = result["severity_prediction"]["class"]
        sev_colors = [COLORS["sev_0"], COLORS["sev_1"], COLORS["sev_2"]]
        sev_color = sev_colors[min(sev_class, 2)]

        sev_card = tk.Frame(cards_frame, bg=COLORS["card"],
                           highlightbackground=sev_color, highlightthickness=2)
        sev_card.pack(side="right", expand=True, fill="both", padx=(5, 0))

        sev_inner = tk.Frame(sev_card, bg=COLORS["card"], padx=15, pady=12)
        sev_inner.pack(fill="both")

        tk.Label(sev_inner, text="SEVERITY LEVEL",
                font=("Segoe UI", 8, "bold"), fg=COLORS["text_sec"],
                bg=COLORS["card"]).pack()
        tk.Label(sev_inner, text=result["severity_prediction"]["label"],
                font=("Segoe UI", 18, "bold"), fg=sev_color,
                bg=COLORS["card"]).pack(pady=5)
        tk.Label(sev_inner, text=f"Confidence: {result['severity_prediction']['confidence']:.1%}",
                font=("Segoe UI", 10), fg=COLORS["text_sec"],
                bg=COLORS["card"]).pack()

        # Show calibrated severity confidence if available
        if result.get("is_calibrated"):
            cal_sev_conf = result['severity_prediction'].get('calibrated_confidence', 0)
            cal_sev_label = result['severity_prediction'].get('calibrated_label', '')
            tk.Label(sev_inner, text=f"Calibrated: {cal_sev_conf:.1%} ✓",
                    font=("Segoe UI", 9, "bold"), fg="#7B1FA2",
                    bg=COLORS["card"]).pack()

        # Severity Breakdown Bars
        bars_card = tk.Frame(self.results_frame, bg=COLORS["card"],
                            highlightbackground=COLORS["border"], highlightthickness=1)
        bars_card.pack(fill="x", pady=(10, 0))

        bars_inner = tk.Frame(bars_card, bg=COLORS["card"], padx=15, pady=12)
        bars_inner.pack(fill="x")

        tk.Label(bars_inner, text="Severity Breakdown",
                font=("Segoe UI", 11, "bold"), fg=COLORS["text"],
                bg=COLORS["card"]).pack(anchor="w", pady=(0, 8))

        bar_colors = [COLORS["sev_0"], COLORS["sev_1"], COLORS["sev_2"]]

        for i, (label, prob) in enumerate(result["severity_prediction"]["all_probabilities"].items()):
            row = tk.Frame(bars_inner, bg=COLORS["card"])
            row.pack(fill="x", pady=3)

            tk.Label(row, text=label, font=("Segoe UI", 9, "bold"),
                    fg=COLORS["text"], bg=COLORS["card"],
                    width=24, anchor="e").pack(side="left")

            bar_track = tk.Frame(row, bg="#f0f0f0", height=22)
            bar_track.pack(side="left", fill="x", expand=True, padx=(10, 10))
            bar_track.pack_propagate(False)

            bar_width = max(prob, 0.02)  # Min width for visibility
            bar_fill = tk.Frame(bar_track, bg=bar_colors[min(i, 2)])
            bar_fill.place(relx=0, rely=0, relwidth=bar_width, relheight=1)

            tk.Label(row, text=f"{prob:.1%}", font=("Segoe UI", 9, "bold"),
                    fg=COLORS["text"], bg=COLORS["card"],
                    width=7, anchor="w").pack(side="left")

        # Calibrated severity bars if available
        if result.get("is_calibrated") and "calibrated_probabilities" in result.get("severity_prediction", {}):
            cal_bars_card = tk.Frame(self.results_frame, bg=COLORS["card"],
                                    highlightbackground="#7B1FA2", highlightthickness=1)
            cal_bars_card.pack(fill="x", pady=(8, 0))

            cal_inner = tk.Frame(cal_bars_card, bg=COLORS["card"], padx=15, pady=12)
            cal_inner.pack(fill="x")

            tk.Label(cal_inner, text="Calibrated Severity Breakdown  ✓",
                    font=("Segoe UI", 11, "bold"), fg="#7B1FA2",
                    bg=COLORS["card"]).pack(anchor="w", pady=(0, 8))

            for i, (label, prob) in enumerate(result["severity_prediction"]["calibrated_probabilities"].items()):
                row = tk.Frame(cal_inner, bg=COLORS["card"])
                row.pack(fill="x", pady=3)

                tk.Label(row, text=label, font=("Segoe UI", 9, "bold"),
                        fg=COLORS["text"], bg=COLORS["card"],
                        width=24, anchor="e").pack(side="left")

                bar_track = tk.Frame(row, bg="#f0f0f0", height=22)
                bar_track.pack(side="left", fill="x", expand=True, padx=(10, 10))
                bar_track.pack_propagate(False)

                bar_width = max(prob, 0.02)
                bar_fill = tk.Frame(bar_track, bg=bar_colors[min(i, 2)])
                bar_fill.place(relx=0, rely=0, relwidth=bar_width, relheight=1)

                tk.Label(row, text=f"{prob:.1%}", font=("Segoe UI", 9, "bold"),
                        fg=COLORS["text"], bg=COLORS["card"],
                        width=7, anchor="w").pack(side="left")

        # Severity Donut Chart
        donut_card = tk.Frame(self.results_frame, bg=COLORS["card"],
                              highlightbackground=COLORS["border"], highlightthickness=1)
        donut_card.pack(fill="x", pady=(10, 0))

        donut_inner = tk.Frame(donut_card, bg=COLORS["card"], padx=15, pady=12)
        donut_inner.pack(fill="x")

        try:
            sev_probs = result["severity_prediction"]["all_probabilities"]
            sev_keys = list(sev_probs.keys())
            sev_vals = [sev_probs[k] * 100 for k in sev_keys]
            sev_short_labels = [k.split(" (")[0] for k in sev_keys]

            has_cal = (result.get("is_calibrated") and
                       "calibrated_probabilities" in result.get("severity_prediction", {}))

            fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
            fig.patch.set_facecolor(COLORS["card"])

            # Filter out near-zero slices for cleaner display
            filtered = [(v, c, l) for v, c, l in zip(sev_vals, bar_colors, sev_short_labels) if v > 0.5]
            if not filtered:
                filtered = list(zip(sev_vals, bar_colors, sev_short_labels))
            f_vals, f_colors, f_labels = zip(*filtered)

            if has_cal:
                cal_probs = result["severity_prediction"]["calibrated_probabilities"]
                cal_vals = [cal_probs[k] * 100 for k in sev_keys]
                # Outer ring: raw
                ax.pie(f_vals, labels=None, colors=f_colors, startangle=90,
                       radius=1.0, wedgeprops=dict(width=0.25, edgecolor='white', linewidth=1.5))
                # Inner ring: calibrated
                cal_filtered = [(v, c) for v, c in zip(cal_vals, bar_colors) if v > 0.5]
                if cal_filtered:
                    cal_v, cal_c = zip(*cal_filtered)
                else:
                    cal_v, cal_c = cal_vals, bar_colors
                cal_alpha = [(int(c[1:3], 16)/255, int(c[3:5], 16)/255, int(c[5:7], 16)/255, 0.5)
                            for c in cal_c]
                ax.pie(cal_v, labels=None, colors=cal_alpha, startangle=90,
                       radius=0.72, wedgeprops=dict(width=0.22, edgecolor='white', linewidth=1))
                ax.set_title("Outer: Raw | Inner: Calibrated", fontsize=7, color='#888', pad=8)
            else:
                ax.pie(f_vals, labels=None, colors=f_colors, startangle=90,
                       wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2))

            # Center text
            predicted = result["severity_prediction"]["label"].split(" (")[0]
            center_color = sev_color
            ax.text(0, 0.08, predicted, ha='center', va='center',
                    fontsize=11, fontweight='bold', color=center_color)
            ax.text(0, -0.15, f'{result["severity_prediction"]["confidence"]:.0%}',
                    ha='center', va='center', fontsize=9, color='#888')

            # Legend
            legend_patches = [mpatches.Patch(color=c, label=f'{l}: {v:.1f}%')
                             for v, c, l in zip(sev_vals, bar_colors, sev_short_labels)]
            ax.legend(handles=legend_patches, loc='lower center',
                     bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=7, frameon=False)

            fig.tight_layout()

            canvas = FigureCanvasTkAgg(fig, master=donut_inner)
            canvas.draw()
            widget = canvas.get_tk_widget()
            widget.configure(height=300)
            widget.pack(fill="x")
            plt.close(fig)
        except Exception as e:
            tk.Label(donut_inner, text=f"Chart error: {e}",
                    font=("Segoe UI", 9), fg=COLORS["danger"],
                    bg=COLORS["card"]).pack()

        # Ground Truth Labels + Phase Comparison
        self.display_ground_truth(self.results_frame)

    def display_ground_truth(self, parent):
        """Display ground truth labels from label_parameters_abnormal.xlsx."""
        if not self.selected_file:
            return

        video_name = Path(self.selected_file).name

        # Ground Truth Labels card
        gt_labels = lookup_gt_labels(video_name)
        gt_card = tk.Frame(parent, bg=COLORS["card"],
                           highlightbackground="#1565C0", highlightthickness=2)
        gt_card.pack(fill="x", pady=(10, 0))

        gt_inner = tk.Frame(gt_card, bg=COLORS["card"], padx=15, pady=10)
        gt_inner.pack(fill="x")

        tk.Label(gt_inner, text="Ground Truth (Dataset Label)",
                font=("Segoe UI", 11, "bold"), fg="#1565C0",
                bg=COLORS["card"]).pack(anchor="w")

        if gt_labels:
            gt_row = tk.Frame(gt_inner, bg=COLORS["card"])
            gt_row.pack(fill="x", pady=(5, 0))

            bin_color = COLORS["danger"] if gt_labels["binary"] == 1 else COLORS["success"]
            tk.Label(gt_row, text="Binary: ", font=("Segoe UI", 10),
                    fg=COLORS["text_sec"], bg=COLORS["card"]).pack(side="left")
            tk.Label(gt_row, text=gt_labels["binary_label"],
                    font=("Segoe UI", 10, "bold"), fg=bin_color,
                    bg=COLORS["card"]).pack(side="left")
        else:
            tk.Label(gt_inner, text="Not available (video not in training dataset)",
                    font=("Segoe UI", 9), fg=COLORS["text_sec"],
                    bg=COLORS["card"]).pack(anchor="w", pady=(3, 0))

    def display_comparison(self, results):
        """Display comparison of all models with table and charts."""
        self.clear_results()

        valid = [r for r in results if "error" not in r]
        if not valid:
            return

        tk.Label(self.results_frame, text="All Models Comparison",
                font=("Segoe UI", 14, "bold"), fg=COLORS["text"],
                bg=COLORS["bg"]).pack(anchor="w", pady=(0, 10))

        # Table card
        table_card = tk.Frame(self.results_frame, bg=COLORS["card"],
                              highlightbackground=COLORS["border"], highlightthickness=1)
        table_card.pack(fill="x")

        table_inner = tk.Frame(table_card, bg=COLORS["card"], padx=15, pady=12)
        table_inner.pack(fill="x")

        # Table header
        headers = ["Model", "Prediction", "Confidence", "Calibrated",
                   "Severity", "Sev. Conf.", "Normal %", "Mild-Mod %", "Sig-Sev %", "Time"]
        header_row = tk.Frame(table_inner, bg=COLORS["primary_dark"])
        header_row.pack(fill="x")

        col_widths = [14, 10, 10, 10, 16, 10, 9, 9, 9, 7]
        for h, w in zip(headers, col_widths):
            tk.Label(header_row, text=h, font=("Segoe UI", 8, "bold"),
                    fg="white", bg=COLORS["primary_dark"],
                    width=w, anchor="center", padx=2, pady=6).pack(side="left")

        # Table rows
        sev_color_map = [COLORS["sev_0"], COLORS["sev_1"], COLORS["sev_2"]]

        for idx, result in enumerate(valid):
            row_bg = "#f8f9fc" if idx % 2 == 0 else COLORS["card"]
            row = tk.Frame(table_inner, bg=row_bg)
            row.pack(fill="x")

            model_color = MODEL_COLORS.get(result["model"], "#999")
            is_abnormal = result["binary_prediction"]["label"] == "Abnormal"
            status_color = COLORS["danger"] if is_abnormal else COLORS["success"]
            sev_class = result["severity_prediction"]["class"]
            sev_color = sev_color_map[min(sev_class, 2)]

            probs = result["severity_prediction"]["all_probabilities"]
            prob_values = list(probs.values())

            cal_text = "--"
            if result.get("is_calibrated"):
                cal_conf = result["binary_prediction"].get("calibrated_confidence", 0)
                cal_text = f"{cal_conf:.1%}"

            cells = [
                (result["model"], model_color, "bold"),
                (result["binary_prediction"]["label"], status_color, "bold"),
                (f"{result['binary_prediction']['confidence']:.1%}", COLORS["text"], "normal"),
                (cal_text, "#7B1FA2" if cal_text != "--" else COLORS["text_sec"], "bold" if cal_text != "--" else "normal"),
                (result["severity_prediction"]["label"], sev_color, "bold"),
                (f"{result['severity_prediction']['confidence']:.1%}", COLORS["text"], "normal"),
                (f"{prob_values[0]:.1%}" if len(prob_values) > 0 else "--", COLORS["sev_0"], "normal"),
                (f"{prob_values[1]:.1%}" if len(prob_values) > 1 else "--", COLORS["sev_1"], "normal"),
                (f"{prob_values[2]:.1%}" if len(prob_values) > 2 else "--", COLORS["sev_2"], "normal"),
                (f"{result['inference_time_ms']}ms", COLORS["text_sec"], "normal"),
            ]

            for (text, color, weight), w in zip(cells, col_widths):
                font = ("Segoe UI", 9, weight) if weight == "bold" else ("Segoe UI", 9)
                tk.Label(row, text=text, font=font, fg=color, bg=row_bg,
                        width=w, anchor="center", padx=2, pady=5).pack(side="left")

        # Charts below the table
        try:
            self._render_comparison_charts(valid)
        except Exception as e:
            import traceback
            traceback.print_exc()
            tk.Label(self.results_frame, text=f"Chart error: {e}",
                    font=("Segoe UI", 10), fg=COLORS["danger"],
                    bg=COLORS["bg"]).pack(anchor="w", pady=10)

    def _render_comparison_charts(self, valid):
        """Render donut and bar charts for comparison view."""
        models = [r["model"] for r in valid]
        model_colors_list = [MODEL_COLORS.get(m, "#999") for m in models]
        n = len(valid)
        # Get severity labels from first valid result's keys
        first_probs = valid[0]["severity_prediction"]["all_probabilities"]
        sev_labels = list(first_probs.keys())
        sev_chart_colors = [COLORS["sev_0"], COLORS["sev_1"], COLORS["sev_2"]]
        # Short display labels for legend
        sev_short = [l.split(" (")[0] for l in sev_labels]

        # ─── Row 1: Individual donut charts per model ───
        donut_card = tk.Frame(self.results_frame, bg=COLORS["card"],
                              highlightbackground=COLORS["border"], highlightthickness=1)
        donut_card.pack(fill="x", pady=(10, 0))

        donut_inner = tk.Frame(donut_card, bg=COLORS["card"], padx=10, pady=10)
        donut_inner.pack(fill="x")

        tk.Label(donut_inner, text="Severity Breakdown per Model",
                font=("Segoe UI", 11, "bold"), fg=COLORS["text"],
                bg=COLORS["card"]).pack(anchor="w", pady=(0, 5))

        cols = min(n, 6)
        rows = (n + cols - 1) // cols
        fig_w = 2.2 * cols
        fig_h = 2.8 * rows
        fig1 = plt.figure(figsize=(fig_w, fig_h), dpi=100)
        fig1.patch.set_facecolor(COLORS["card"])

        for idx, r in enumerate(valid):
            ax = fig1.add_subplot(rows, cols, idx + 1)
            probs = r["severity_prediction"]["all_probabilities"]
            sizes = [probs.get(s, 0) * 100 for s in sev_labels]
            model_color = MODEL_COLORS.get(r["model"], "#999")

            # Filter out zero slices
            filtered_sizes = []
            filtered_colors = []
            for s, c in zip(sizes, sev_chart_colors):
                if s > 0.5:
                    filtered_sizes.append(s)
                    filtered_colors.append(c)

            if not filtered_sizes:
                filtered_sizes = sizes
                filtered_colors = sev_chart_colors

            ax.pie(filtered_sizes, labels=None, colors=filtered_colors, startangle=90,
                   wedgeprops=dict(width=0.45, edgecolor='white', linewidth=1.5))

            # Center: prediction label
            is_abnormal = r["binary_prediction"]["label"] == "Abnormal"
            center_color = COLORS["danger"] if is_abnormal else COLORS["success"]
            ax.text(0, 0.08, r["binary_prediction"]["label"],
                    ha='center', va='center', fontsize=8, fontweight='bold',
                    color=center_color)
            ax.text(0, -0.18, f'{r["binary_prediction"]["confidence"]:.0%}',
                    ha='center', va='center', fontsize=7, color='#888')

            ax.set_title(r["model"], fontsize=9, fontweight='bold',
                        color=model_color, pad=8)

        # Shared legend
        legend_patches = [mpatches.Patch(color=c, label=l)
                         for c, l in zip(sev_chart_colors, sev_short)]
        fig1.legend(handles=legend_patches, loc='lower center',
                   ncol=3, fontsize=7, frameon=False,
                   bbox_to_anchor=(0.5, 0.01))

        fig1.tight_layout(pad=1.5, rect=[0, 0.06, 1, 1])

        canvas1 = FigureCanvasTkAgg(fig1, master=donut_inner)
        canvas1.draw()
        widget1 = canvas1.get_tk_widget()
        widget1.configure(height=int(fig_h * 100))
        widget1.pack(fill="x")
        plt.close(fig1)

        # ─── Row 2: Bar charts (confidence + severity stacked) ───
        bar_card = tk.Frame(self.results_frame, bg=COLORS["card"],
                            highlightbackground=COLORS["border"], highlightthickness=1)
        bar_card.pack(fill="x", pady=(10, 0))

        bar_inner = tk.Frame(bar_card, bg=COLORS["card"], padx=10, pady=10)
        bar_inner.pack(fill="x")

        fig2 = plt.figure(figsize=(11, 3.5), dpi=100)
        fig2.patch.set_facecolor(COLORS["card"])
        y = np.arange(n)

        # Left: Binary Confidence Horizontal Bars
        ax2 = fig2.add_subplot(1, 2, 1)
        raw_confs = [r["binary_prediction"]["confidence"] * 100 for r in valid]

        bars = ax2.barh(y, raw_confs, 0.6, color=model_colors_list,
                       edgecolor='white', linewidth=0.5, alpha=0.85)

        for i, (bar, conf) in enumerate(zip(bars, raw_confs)):
            ax2.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                    f'{conf:.1f}%', ha='left', va='center', fontsize=7, color='#555')

        ax2.set_yticks(y)
        ax2.set_yticklabels(models, fontsize=8)
        ax2.set_xlabel('Confidence (%)', fontsize=8)
        ax2.set_xlim(0, 110)
        ax2.set_title('Binary Confidence', fontsize=10, fontweight='bold', pad=10)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.set_facecolor('#fafbfd')
        ax2.invert_yaxis()

        # Right: Stacked Severity Horizontal Bars
        ax3 = fig2.add_subplot(1, 2, 2)

        lefts = np.zeros(n)
        for i, sev_label in enumerate(sev_labels):
            vals = []
            for r in valid:
                probs = r["severity_prediction"]["all_probabilities"]
                vals.append(probs.get(sev_label, 0) * 100)
            ax3.barh(y, vals, 0.6, left=lefts, color=sev_chart_colors[i],
                    edgecolor='white', linewidth=0.5, label=sev_short[i])
            lefts += np.array(vals)

        ax3.set_yticks(y)
        ax3.set_yticklabels(models, fontsize=8)
        ax3.set_xlabel('Probability (%)', fontsize=8)
        ax3.set_xlim(0, 105)
        ax3.set_title('Severity Breakdown', fontsize=10, fontweight='bold', pad=10)
        ax3.legend(fontsize=6, loc='lower right')
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)
        ax3.set_facecolor('#fafbfd')
        ax3.invert_yaxis()

        fig2.tight_layout(pad=2.0)

        canvas2 = FigureCanvasTkAgg(fig2, master=bar_inner)
        canvas2.draw()
        widget2 = canvas2.get_tk_widget()
        widget2.configure(height=350)
        widget2.pack(fill="x")
        plt.close(fig2)

        # Ground Truth Labels + Phase Comparison
        self.display_ground_truth(self.results_frame)

    def run_annotated_video(self):
        """Generate annotated video with skeleton overlay and phase detection."""
        if self.is_processing or not self.selected_file:
            return

        model_name = self.model_var.get()
        self.set_processing(True, f"Generating annotated video with {model_name}...")

        def worker():
            try:
                self.root.after(0, lambda: self.status_label.config(
                    text="Step 1/3: Extracting keypoints with MediaPipe..."))

                video_path = self.selected_file
                output_path = RESULTS_DIR / f"annotated_{Path(video_path).stem}.mp4"

                self.root.after(0, lambda: self.status_label.config(
                    text="Step 2/3: Running prediction & phase segmentation..."))

                result_path = generate_annotated_video(
                    video_path, model_name=model_name, output_path=str(output_path)
                )

                if result_path is None:
                    self.root.after(0, lambda: messagebox.showerror(
                        "Error", "Failed to generate annotated video.\nEnsure the person is visible in the video."))
                    self.root.after(0, lambda: self.set_processing(False))
                    return

                self.root.after(0, lambda: self.status_label.config(
                    text="Step 3/3: Opening video..."))

                # Open the video with default system player
                result_path_str = str(result_path)
                if os.name == 'nt':  # Windows
                    os.startfile(result_path_str)
                elif os.name == 'posix':  # macOS/Linux
                    subprocess.run(["open" if os.uname().sysname == "Darwin" else "xdg-open",
                                   result_path_str])

                self.root.after(0, lambda: self.set_processing(False))
                self.root.after(0, lambda: self.status_label.config(
                    text=f"Annotated video saved: {output_path.name} (opened in video player)",
                    fg=COLORS["success"]))

                # Show info in results area
                self.root.after(0, lambda: self.display_annotated_info(result_path_str, model_name))

            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
                self.root.after(0, lambda: self.set_processing(False))
                self.root.after(0, lambda: self.status_label.config(
                    text=f"Error: {e}", fg=COLORS["danger"]))

        threading.Thread(target=worker, daemon=True).start()

    def display_annotated_info(self, video_path, model_name):
        """Display info about the generated annotated video."""
        self.clear_results()

        info_card = tk.Frame(self.results_frame, bg=COLORS["card"],
                            highlightbackground="#7B1FA2", highlightthickness=2)
        info_card.pack(fill="x", pady=(0, 10))

        inner = tk.Frame(info_card, bg=COLORS["card"], padx=15, pady=15)
        inner.pack(fill="x")

        tk.Label(inner, text="\u2714 Annotated Video Generated Successfully",
                font=("Segoe UI", 13, "bold"), fg="#7B1FA2",
                bg=COLORS["card"]).pack(anchor="w")

        tk.Label(inner, text=f"Model: {model_name}",
                font=("Segoe UI", 10), fg=COLORS["text_sec"],
                bg=COLORS["card"]).pack(anchor="w", pady=(5, 0))

        tk.Label(inner, text=f"Saved to: {video_path}",
                font=("Segoe UI", 9), fg=COLORS["text_sec"],
                bg=COLORS["card"], wraplength=800).pack(anchor="w", pady=(2, 0))

        tk.Label(inner, text="The video includes: skeleton overlay, phase labels (P1-P5), "
                            "prediction result, frame counter, and phase timeline bar.",
                font=("Segoe UI", 9), fg=COLORS["text_sec"],
                bg=COLORS["card"], wraplength=800).pack(anchor="w", pady=(8, 0))

        # Reopen button
        def reopen():
            if os.name == 'nt':
                os.startfile(video_path)
            elif os.name == 'posix':
                subprocess.run(["open" if os.uname().sysname == "Darwin" else "xdg-open",
                               video_path])

        open_btn = tk.Button(inner, text="\u25B6 Open Video Again",
                            font=("Segoe UI", 10, "bold"),
                            bg="#7B1FA2", fg="white",
                            activebackground="#6A1B9A",
                            activeforeground="white",
                            relief="flat", padx=20, pady=6,
                            cursor="hand2", command=reopen)
        open_btn.pack(anchor="w", pady=(10, 0))


def main():
    root = tk.Tk()

    # Set window icon and style
    style = ttk.Style()
    style.theme_use("clam")

    app = GaitGuardianApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
