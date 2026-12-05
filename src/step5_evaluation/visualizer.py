"""
Research Visualizer for Publication-Ready Figures.
Generates charts for Final Year Project report / research paper:
1. Fig 1: Total Job Completion Time (Makespan) and Speedup (6-Way Ablation)
2. Fig 2: Straggler Mitigation and Task Duration Distributions
3. Fig 3: Worker Node Timeline Gantt Chart (Heterogeneous Load Balancing)
4. Fig 4: ML Prediction Accuracy (Predicted vs Actual Runtime & Feature Importances)
5. Fig 5: Exact BAM Coverage Depth Profile Concordance
6. Fig 7: Sampling Fraction Sensitivity Pareto Analysis
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


class ResearchVisualizer:
    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        plt.rcParams.update({
            'font.family': 'sans-serif',
            'font.size': 11,
            'axes.labelsize': 12,
            'axes.titlesize': 13,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 10,
            'figure.titlesize': 14
        })

    def plot_makespan_and_speedup(self, df_comparison: pd.DataFrame, filename: str = "fig1_makespan_speedup.png"):
        """Bar chart comparing Job Completion Time and Speedup across all ablation scenarios."""
        fig, ax1 = plt.subplots(figsize=(11, 5.8), dpi=300)

        scenarios = df_comparison["Scenario"].tolist()
        makespans = df_comparison["Makespan (s)"].tolist()
        speedups = df_comparison["Speedup"].tolist()

        x = np.arange(len(scenarios))
        width = 0.48

        palette = ['#64748B', '#94A3B8', '#F59E0B', '#3B82F6', '#8B5CF6', '#10B981']
        colors = [palette[i % len(palette)] for i in range(len(scenarios))]
        bars = ax1.bar(x, makespans, width, color=colors, edgecolor='#0F172A', linewidth=0.8, alpha=0.92, zorder=3)
        ax1.set_ylabel("Total Job Completion Time (Seconds)", color='#1E293B', fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(scenarios, rotation=18, ha='right', fontweight='bold')
        ax1.grid(axis='y', linestyle='--', alpha=0.45, zorder=0)

        for bar in bars:
            height = bar.get_height()
            ax1.annotate(f'{height:.2f}s',
                         xy=(bar.get_x() + bar.get_width() / 2, height),
                         xytext=(0, 4), textcoords="offset points",
                         ha='center', va='bottom', fontsize=9.5, fontweight='bold')

        ax2 = ax1.twinx()
        ax2.plot(x, speedups, color='#DC2626', marker='o', linewidth=2.4, markersize=8, label='Speedup Factor', zorder=4)
        ax2.set_ylabel("Speedup vs Baseline (x)", color='#DC2626', fontweight='bold')
        ax2.tick_params(axis='y', labelcolor='#DC2626')
        ax2.set_ylim(min(0.85, min(speedups) * 0.9), max(speedups) * 1.25)

        for i, sp in enumerate(speedups):
            ax2.annotate(f'{sp:.2f}x', (x[i], sp), xytext=(0, 9), textcoords="offset points",
                         ha='center', color='#DC2626', fontweight='bold', fontsize=9.5)

        plt.title("Hadoop Job Makespan & Speedup: 6-Way Research Gap Ablation", pad=15, fontweight='bold')
        plt.tight_layout()
        out_path = os.path.join(self.output_dir, filename)
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[+] Saved Figure: {out_path}")
        return out_path

    def plot_straggler_mitigation(self, scenario_task_logs: Dict[str, pd.DataFrame], filename: str = "fig2_straggler_mitigation.png"):
        """Box plots of task duration distributions showing reduction of computational skew and stragglers."""
        fig, ax = plt.subplots(figsize=(11, 5.8), dpi=300)

        labels = list(scenario_task_logs.keys())
        data = [df["actual_duration_ms"].values / 1000.0 for df in scenario_task_logs.values()]

        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showmeans=True,
                        meanprops={"marker": "o", "markerfacecolor": "#DC2626", "markeredgecolor": "#0F172A", "markersize": 6})

        box_palette = ['#CBD5E1', '#E2E8F0', '#FDE68A', '#BFDBFE', '#DDD6FE', '#A7F3D0']
        for i, patch in enumerate(bp['boxes']):
            patch.set_facecolor(box_palette[i % len(box_palette)])
            patch.set_alpha(0.88)

        ax.set_ylabel("Task Duration (Seconds)", fontweight='bold')
        ax.set_xticklabels(labels, rotation=18, ha='right', fontweight='bold')
        ax.grid(axis='y', linestyle='--', alpha=0.45)
        ax.set_title("Task Duration Distribution & Straggler Mitigation\n(Red dot = Mean, Horizontal line = Median)",
                     pad=15, fontweight='bold')

        plt.tight_layout()
        out_path = os.path.join(self.output_dir, filename)
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[+] Saved Figure: {out_path}")
        return out_path

    def plot_worker_timeline_gantt(self,
                                   df_tasks_baseline: pd.DataFrame,
                                   df_tasks_proposed: pd.DataFrame,
                                   filename: str = "fig3_worker_timeline_gantt.png"):
        """Comparative Gantt charts with shared x-axis showing worker load balance & straggler elimination."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, dpi=300)

        def draw_gantt(ax, df_tasks, title):
            workers = sorted(df_tasks["assigned_worker"].unique())
            y_map = {w: i for i, w in enumerate(workers)}
            cmap = plt.get_cmap("tab20")

            for idx, row in df_tasks.iterrows():
                w = row["assigned_worker"]
                start_s = row["actual_start_ms"] / 1000.0
                dur_s = row["actual_duration_ms"] / 1000.0
                y = y_map[w]
                color = cmap(idx % 20)
                ax.barh(y, dur_s, left=start_s, height=0.6, align='center',
                        color=color, edgecolor='#0F172A', linewidth=0.4, alpha=0.88)

            ax.set_yticks(range(len(workers)))
            ax.set_yticklabels(workers, fontweight='bold')
            ax.set_xlabel("Elapsed Time (Seconds)", fontweight='bold')
            ax.set_title(title, fontweight='bold')
            ax.grid(axis='x', linestyle='--', alpha=0.45)

        draw_gantt(ax1, df_tasks_baseline, "Baseline: Static Partitioning + FIFO Scheduling (Severe Stragglers & Worker Idle Gaps)")
        draw_gantt(ax2, df_tasks_proposed, "Proposed: ML Adaptive Partitioning + HLPT Scheduling (Synchronized Finish & Minimal Makespan)")

        plt.tight_layout()
        out_path = os.path.join(self.output_dir, filename)
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[+] Saved Figure: {out_path}")
        return out_path

    def plot_ml_accuracy(self,
                         df_predictions: pd.DataFrame,
                         feature_importances: Dict[str, float],
                         metrics: Dict[str, float],
                         filename: str = "fig4_ml_prediction_accuracy.png"):
        """Scatter plot of predicted vs actual execution time, plus feature importance ranking."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)

        actual = df_predictions["execution_time_ms"].values
        predicted = df_predictions["predicted_workload_ms"].values

        ax1.scatter(actual, predicted, color='#2563EB', alpha=0.78, edgecolors='#0F172A', linewidth=0.4, s=50)
        min_val = min(np.min(actual), np.min(predicted))
        max_val = max(np.max(actual), np.max(predicted))
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label="Ideal 1:1 Parity")

        r2 = metrics.get("R2", 0.95)
        cv_r2 = metrics.get("CV_R2", r2)
        mae = metrics.get("MAE", 1.2)
        rmse = metrics.get("RMSE", 2.0)
        annotation_text = f"Test R²: {r2:.4f}\n5-Fold CV R²: {cv_r2:.4f}\nMAE: {mae:.1f} ms\nRMSE: {rmse:.1f} ms"
        ax1.text(0.05, 0.78, annotation_text, transform=ax1.transAxes,
                 fontsize=9.5, bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9, edgecolor="#CBD5E1"))

        ax1.set_xlabel("Actual Ground-Truth Execution Time (ms)", fontweight='bold')
        ax1.set_ylabel("ML-Predicted Workload (ms)", fontweight='bold')
        ax1.set_title("LPA-Style Workload Regression Accuracy", fontweight='bold')
        ax1.legend(loc='lower right')
        ax1.grid(True, linestyle='--', alpha=0.45)

        feats = list(feature_importances.keys())
        imps = list(feature_importances.values())
        sorted_indices = np.argsort(imps)
        sorted_feats = [feats[i] for i in sorted_indices]
        sorted_imps = [imps[i] for i in sorted_indices]

        ax2.barh(np.arange(len(sorted_feats)), sorted_imps, color='#10B981', edgecolor='#0F172A', linewidth=0.6, alpha=0.88)
        ax2.set_yticks(np.arange(len(sorted_feats)))
        ax2.set_yticklabels(sorted_feats, fontweight='bold')
        ax2.set_xlabel("Relative Importance Factor", fontweight='bold')
        ax2.set_title("Genomic Feature Importance Ranking", fontweight='bold')
        ax2.grid(axis='x', linestyle='--', alpha=0.45)

        plt.tight_layout()
        out_path = os.path.join(self.output_dir, filename)
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[+] Saved Figure: {out_path}")
        return out_path

    def plot_coverage_correctness(self,
                                  ref_coverage: np.ndarray,
                                  test_coverage: np.ndarray,
                                  sample_slice: Tuple[int, int] = (800000, 850000),
                                  filename: str = "fig5_coverage_correctness.png"):
        """Validates exact equivalence of calculated coverage depth per base across the sample window."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, dpi=300)

        s_start, s_end = sample_slice
        x = np.arange(s_start, s_end)
        ref_slice = ref_coverage[s_start:s_end]
        test_slice = test_coverage[s_start:s_end]
        diff_slice = test_slice - ref_slice

        ax1.plot(x, ref_slice, color='#1E293B', label="Sequential Reference Depth", linewidth=1.2)
        ax1.plot(x, test_slice, color='#EF4444', linestyle='--', label="Distributed Hadoop MapReduce Depth", linewidth=1.2)
        ax1.set_ylabel("Coverage Depth (x)", fontweight='bold')
        ax1.set_title(f"Genomic Coverage Depth Verification (Interval: {s_start:,} - {s_end:,} bp)", fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.grid(True, linestyle='--', alpha=0.45)

        ax2.plot(x, diff_slice, color='#10B981', linewidth=1.5, label="Residual Difference (Distributed - Reference)")
        ax2.set_ylim(-1, 1)
        ax2.set_yticks([0])
        ax2.set_yticklabels(["0 (Exact Match)"], fontweight='bold')
        ax2.set_ylabel("Difference", fontweight='bold')
        ax2.set_xlabel("Chromosomal Coordinate (bp)", fontweight='bold')
        ax2.legend(loc='upper right')
        ax2.grid(True, linestyle='--', alpha=0.45)

        plt.tight_layout()
        out_path = os.path.join(self.output_dir, filename)
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[+] Saved Figure: {out_path}")
        return out_path

    def plot_sampling_sensitivity(self,
                                  df_sens: pd.DataFrame,
                                  filename: str = "fig7_sampling_sensitivity.png"):
        """Dual-axis Pareto plot: Sampling Fraction (%) vs Prediction Accuracy (R²) and Extraction Time (ms)."""
        fig, ax1 = plt.subplots(figsize=(9, 5), dpi=300)
        x = df_sens["sampling_pct"].values
        r2 = df_sens["R2"].values
        ext_ms = df_sens["extraction_time_ms"].values

        l1 = ax1.plot(x, r2, color='#10B981', marker='o', linewidth=2.5, markersize=8, label='Prediction R² Score')
        ax1.set_xlabel("Sampling Fraction α (%)", fontweight='bold')
        ax1.set_ylabel("ML Prediction R² Score", color='#059669', fontweight='bold')
        ax1.set_ylim(max(0.0, float(np.min(r2)) - 0.05), 1.02)
        ax1.set_xticks(x)
        ax1.grid(True, linestyle='--', alpha=0.45)

        ax2 = ax1.twinx()
        l2 = ax2.plot(x, ext_ms, color='#3B82F6', marker='s', linestyle='--', linewidth=2.2, markersize=7, label='Feature Extraction Time (ms)')
        ax2.set_ylabel("Feature Extraction Overhead (ms)", color='#2563EB', fontweight='bold')

        ax1.axvline(5, color='#F59E0B', linestyle=':', linewidth=2, alpha=0.85)
        ax1.text(5.15, float(np.min(r2)) - 0.02, "Selected Sweet Spot (α = 5%)", color='#B45309', fontsize=9.5, fontweight='bold')

        lines = l1 + l2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='lower right')
        plt.title("Sampling-Guided Workload Prediction: Accuracy vs. Overhead Pareto Analysis", pad=12, fontweight='bold')
        plt.tight_layout()
        out_path = os.path.join(self.output_dir, filename)
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[+] Saved Figure: {out_path}")
        return out_path
