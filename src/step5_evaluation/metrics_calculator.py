"""
Metrics Calculator for Distributed Performance Evaluation.
Evaluates:
- Total Job Completion Time (Makespan)
- Speedup vs Baseline
- Straggler Duration & Straggler Ratio
- Load Imbalance (Standard Deviation & Coefficient of Variation)
- Cluster Resource Utilization Efficiency
- Overhead ratio (Sampling + Scheduling overhead vs total runtime)
- Coverage Correctness (concordance with reference exact output)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


class MetricsCalculator:
    @staticmethod
    def calculate_scenario_metrics(scenario_name: str,
                                   df_tasks: pd.DataFrame,
                                   worker_profiles: Dict[str, Dict],
                                   overhead_ms: float = 0.0) -> Dict[str, float]:
        """
        Calculates comprehensive performance metrics for a single scheduling/partitioning scenario.
        """
        finish_times = df_tasks["actual_finish_ms"].values
        durations = df_tasks["actual_duration_ms"].values

        # Per-worker completion times (Lambda_i) across all cluster workers
        worker_finish_map = {w: 0.0 for w in worker_profiles}
        grouped_max = df_tasks.groupby("assigned_worker")["actual_finish_ms"].max().to_dict()
        for w, f_time in grouped_max.items():
            worker_finish_map[w] = float(f_time)

        worker_finishes = np.array(list(worker_finish_map.values()), dtype=float)
        compute_makespan = float(np.max(worker_finishes)) if len(worker_finishes) > 0 else 0.0
        makespan = compute_makespan + overhead_ms

        # True Straggler Latency per Research Proposal Eq. (Section 5): max_i(Lambda_i) - min_i(Lambda_i)
        earliest_worker_finish = float(np.min(worker_finishes)) if len(worker_finishes) > 0 else 0.0
        straggler_duration = float(compute_makespan - earliest_worker_finish)

        # Jain's Fairness Index across workers: (sum(L_i))^2 / (M * sum(L_i^2))
        num_workers = len(worker_profiles)
        sum_w = float(np.sum(worker_finishes))
        sum_w_sq = float(np.sum(worker_finishes ** 2))
        jains_fairness = (sum_w ** 2) / (num_workers * sum_w_sq) if (num_workers > 0 and sum_w_sq > 0) else 1.0

        # Load Imbalance Factor (LIF): max_i(Lambda_i) / mean(Lambda_i)
        mean_worker_finish = float(np.mean(worker_finishes)) if len(worker_finishes) > 0 else 1.0
        load_imbalance_factor = compute_makespan / mean_worker_finish if mean_worker_finish > 0 else 1.0

        # Total cluster idle waste (sum of idle gaps across all workers waiting for straggler)
        total_idle_ms = float(np.sum(compute_makespan - worker_finishes))

        dur_mean = float(np.mean(durations))
        dur_std = float(np.std(durations))
        dur_cv = dur_std / dur_mean if dur_mean > 0 else 0.0

        # Straggler ratio: Max task duration / Median task duration
        dur_median = float(np.median(durations))
        straggler_ratio = (float(np.max(durations)) / dur_median) if dur_median > 0 else 1.0

        # Cluster resource utilization
        total_cluster_time = makespan * num_workers
        total_active_compute = float(np.sum(durations))
        utilization_pct = (total_active_compute / total_cluster_time * 100.0) if total_cluster_time > 0 else 0.0

        # Per-worker load summary
        worker_loads = {w: round(worker_finish_map[w], 2) for w in worker_profiles}
        worker_tasks = {w: int((df_tasks["assigned_worker"] == w).sum()) for w in worker_profiles}

        return {
            "scenario": scenario_name,
            "makespan_ms": round(makespan, 2),
            "makespan_sec": round(makespan / 1000.0, 3),
            "compute_makespan_sec": round(compute_makespan / 1000.0, 3),
            "straggler_duration_ms": round(straggler_duration, 2),
            "straggler_ratio": round(straggler_ratio, 2),
            "jains_fairness_index": round(jains_fairness, 4),
            "load_imbalance_factor": round(load_imbalance_factor, 4),
            "total_idle_waste_sec": round(total_idle_ms / 1000.0, 3),
            "duration_std_ms": round(dur_std, 2),
            "duration_cv": round(dur_cv, 4),
            "cluster_utilization_pct": round(utilization_pct, 2),
            "overhead_ms": round(overhead_ms, 2),
            "overhead_pct": round((overhead_ms / makespan * 100.0), 3) if makespan > 0 else 0.0,
            "total_tasks": len(df_tasks),
            "worker_loads": worker_loads,
            "worker_task_counts": worker_tasks
        }

    @staticmethod
    def compare_against_baseline(benchmark_results: List[Dict]) -> pd.DataFrame:
        """
        Computes comparative speedup and straggler reduction against the baseline scenario (first entry).
        """
        baseline_makespan = benchmark_results[0]["makespan_ms"]
        baseline_straggler = benchmark_results[0]["straggler_duration_ms"]

        comparison_rows = []
        for res in benchmark_results:
            makespan = res["makespan_ms"]
            straggler = res["straggler_duration_ms"]

            speedup = baseline_makespan / makespan if makespan > 0 else 1.0
            runtime_reduction_pct = ((baseline_makespan - makespan) / baseline_makespan) * 100.0
            straggler_reduction_pct = ((baseline_straggler - straggler) / baseline_straggler) * 100.0 if baseline_straggler > 0 else 0.0

            row = {
                "Scenario": res["scenario"],
                "Makespan (s)": res["makespan_sec"],
                "Speedup": round(speedup, 2),
                "Runtime Reduction (%)": round(runtime_reduction_pct, 2),
                "Straggler Latency (s)": round(straggler / 1000.0, 3),
                "Straggler Reduction (%)": round(straggler_reduction_pct, 2),
                "Cluster Utilization (%)": res["cluster_utilization_pct"],
                "Jain's Fairness": res.get("jains_fairness_index", 1.0),
                "Load Imbalance (LIF)": res.get("load_imbalance_factor", 1.0),
                "Idle Waste (s)": res.get("total_idle_waste_sec", 0.0),
                "Duration CV": res["duration_cv"],
                "Overhead (ms)": res["overhead_ms"],
                "Total Partitions": res["total_tasks"]
            }
            comparison_rows.append(row)

        return pd.DataFrame(comparison_rows)
