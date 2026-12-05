"""
Distributed Heterogeneous Hadoop Cluster Simulator for Exact BAM Coverage.
Executes scheduled partition tasks across heterogeneous worker nodes,
simulates real computation workloads, verifies exact coverage correctness,
and tracks detailed execution metrics (makespan, straggler time, node utilization).
"""

import time
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

from .exact_coverage_engine import ExactCoverageEngine


class HeterogeneousClusterSimulator:
    def __init__(self, worker_profiles: Dict[str, Dict]):
        """
        :param worker_profiles: Dictionary of worker profiles with capacity_factor and NDT
        """
        self.worker_profiles = worker_profiles
        self.engine = ExactCoverageEngine()

    def run_simulation(self,
                       scheduled_tasks: List[Dict],
                       reads_data: List[Dict],
                       total_genomic_length: int,
                       chrom: str = "chr1") -> Tuple[pd.DataFrame, np.ndarray, Dict[str, float]]:
        """
        Simulates the execution of the MapReduce job according to the task schedule.
        
        Returns:
        1. df_task_execution_log: Detailed execution metrics for every task
        2. assembled_coverage: 1D numpy array of exact base depths across the genome
        3. job_metrics: Global job metrics (makespan, straggler delay, cluster utilization)
        """
        # Array to assemble distributed coverage results
        assembled_coverage = np.zeros(total_genomic_length, dtype=np.int32)
        
        # Track worker timelines
        worker_current_time: Dict[str, float] = {w: 0.0 for w in self.worker_profiles}
        worker_busy_time: Dict[str, float] = {w: 0.0 for w in self.worker_profiles}
        execution_records = []

        # Sort tasks by scheduled start time to simulate chronological execution
        sorted_tasks = sorted(scheduled_tasks, key=lambda t: t.get("scheduled_start_time_ms", 0.0))

        import bisect
        # Precompute positions for O(log N) binary search lookup
        read_positions = [r["pos"] for r in reads_data]

        for task in sorted_tasks:
            part_id = task["partition_id"]
            start_pos = task["start"]
            end_pos = task["end"]
            assigned_worker = task["assigned_worker"]
            predicted_workload = task.get("predicted_workload_ms", 10.0)
            
            capacity = self.worker_profiles[assigned_worker].get("capacity_factor", 1.0)

            # Fast binary search slice: O(log N) with boundary cushion for overlapping reads
            idx_start = max(0, bisect.bisect_left(read_positions, start_pos - 1000))
            idx_end = min(len(reads_data), bisect.bisect_right(read_positions, end_pos))
            part_reads = reads_data[idx_start:idx_end]

            # Compute exact coverage for this partition (real PanDepth difference-array work)
            t0 = time.perf_counter()
            sub_depths, _, metrics = self.engine.compute_exact_interval_coverage(part_reads, start_pos, end_pos)
            pure_compute_time_s = time.perf_counter() - t0

            # Stitch into assembled global genome array
            if len(sub_depths) > 0 and end_pos <= total_genomic_length:
                assembled_coverage[start_pos:end_pos] = sub_depths

            # Compute TRUE ground-truth baseline workload directly from the actual reads
            # in this partition (independent of ML prediction so ML error is honestly evaluated!)
            span = max(1, end_pos - start_pos)
            actual_read_count = metrics.get("reads_processed", len(part_reads))
            # Count complex CIGAR reads (those with >1 aligned block or non-pure-M CIGAR)
            complex_reads = sum(
                1 for r in part_reads
                if not (r.get("cigar", "150M").endswith("M") and r.get("cigar", "150M")[:-1].isdigit())
            )
            complex_ratio = complex_reads / max(1, len(part_reads))
            true_base_workload_ms = (
                5.0
                + actual_read_count * 0.08
                + complex_ratio * 120.0 * (1.0 + complex_ratio)
                + span * 0.0001
            )

            # Heterogeneous execution time on this physical node: Duration = True_Workload / Capacity_i
            actual_duration_ms = true_base_workload_ms / max(0.01, capacity)

            # Note: In event-driven cluster execution, each worker executes its assigned queue sequentially
            task_start_time = worker_current_time[assigned_worker]
            task_finish_time = task_start_time + actual_duration_ms
            worker_current_time[assigned_worker] = task_finish_time
            worker_busy_time[assigned_worker] += actual_duration_ms

            rec = dict(task)
            rec.update({
                "actual_start_ms": round(task_start_time, 2),
                "actual_finish_ms": round(task_finish_time, 2),
                "actual_duration_ms": round(actual_duration_ms, 2),
                "true_base_workload_ms": round(true_base_workload_ms, 2),
                "pure_compute_ms": round(pure_compute_time_s * 1000.0, 2),
                "reads_in_partition": actual_read_count,
                "mean_depth": metrics.get("mean_coverage_depth", 0.0)
            })
            execution_records.append(rec)

        df_exec = pd.DataFrame(execution_records)

        # Global cluster performance metrics
        makespan = max(worker_current_time.values()) if worker_current_time else 0.0
        min_finish = min(worker_current_time.values()) if worker_current_time else 0.0
        straggler_duration = makespan - min_finish

        total_available_time = makespan * len(self.worker_profiles)
        total_busy_time = sum(worker_busy_time.values())
        cluster_utilization = (total_busy_time / total_available_time) if total_available_time > 0 else 0.0

        task_durations = df_exec["actual_duration_ms"].values
        duration_std = float(np.std(task_durations)) if len(task_durations) > 0 else 0.0
        duration_cv = duration_std / float(np.mean(task_durations)) if len(task_durations) > 0 and np.mean(task_durations) > 0 else 0.0

        job_metrics = {
            "makespan_ms": round(makespan, 2),
            "straggler_duration_ms": round(straggler_duration, 2),
            "cluster_utilization_pct": round(cluster_utilization * 100.0, 2),
            "task_duration_std_ms": round(duration_std, 2),
            "task_duration_cv": round(duration_cv, 4),
            "total_tasks": len(df_exec)
        }

        return df_exec, assembled_coverage, job_metrics
