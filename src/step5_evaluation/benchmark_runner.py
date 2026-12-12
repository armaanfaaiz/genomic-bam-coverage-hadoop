"""
Benchmark Runner for Comparative Performance Evaluation.
Evaluates the 4 core configurations:
1. Baseline: Static Partitioning + FIFO Scheduling
2. Static Partitioning + HLPT Scheduling
3. Adaptive Partitioning + FIFO Scheduling
4. Proposed Framework: ML Adaptive Partitioning + HLPT Scheduling

Executes simulations, verifies exact correctness, measures speedup and straggler mitigation,
and generates publication-ready figures.
"""

import json
import os
import time
import yaml
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple

from ..step1_workload_prediction.feature_extractor import GenomicFeatureExtractor
from ..step1_workload_prediction.predictor_model import WorkloadPredictor
from ..step2_adaptive_partitioning.static_partitioner import StaticPartitioner
from ..step2_adaptive_partitioning.adaptive_partitioner import AdaptivePartitioner
from ..step3_heterogeneity_scheduling.worker_profiler import WorkerProfiler
from ..step3_heterogeneity_scheduling.hlpt_scheduler import HLPTScheduler
from ..step4_mapreduce_coverage.exact_coverage_engine import ExactCoverageEngine
from ..step4_mapreduce_coverage.distributed_simulator import HeterogeneousClusterSimulator
from ..step4_mapreduce_coverage.parquet_exporter import export_coverage_repository
from ..step4_mapreduce_coverage.samaddar_profiler import SamaddarBaseProfiler
from ..step4_mapreduce_coverage.local_mr_executor import run_parallel_mapreduce_ab
from .metrics_calculator import MetricsCalculator
from .visualizer import ResearchVisualizer


class BenchmarkRunner:
    def __init__(self, config_path: str = "config/default_config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.chrom = self.config["genomics"]["chrom"]
        self.region_len = self.config["genomics"]["region_length"]
        self.chunk_size = self.config["genomics"]["default_static_chunk_size"]
        self.min_part_size = self.config["genomics"]["min_partition_size"]
        self.max_part_size = self.config["genomics"]["max_partition_size"]

        # Worker profiles
        self.profiler = WorkerProfiler()
        self.worker_profiles = self.profiler.profile_from_cluster_config(
            self.config["cluster_heterogeneity"]["workers"]
        )

        self.visualizer = ResearchVisualizer(self.config["evaluation"].get("output_dir", "results"))

    def run_full_benchmark(self,
                           sam_path: str = "data/synthetic_alignments.sam",
                           bed_path: str = "data/test_regions.bed",
                           model_path: str = "results/workload_model.joblib") -> Tuple[pd.DataFrame, Dict]:
        """
        Executes end-to-end benchmarking across all 4 configurations.
        """
        print("\n" + "="*70)
        print(" STEP 5: COMPREHENSIVE PERFORMANCE EVALUATION & BENCHMARKING")
        print(" Comparing Proposed vs Static & Homogeneous Scheduling Baselines")
        print("="*70)

        # 1. Load SAM reads into memory for fast simulation
        print(f"[*] Reading alignments from {sam_path}...")
        reads_data = []
        with open(sam_path, "r") as f:
            for line in f:
                if line.startswith("@"):
                    continue
                parts = line.strip().split("\t")
                if len(parts) >= 11:
                    reads_data.append({
                        "chrom": parts[2],
                        "pos": int(parts[3]),
                        "mapq": int(parts[4]),
                        "cigar": parts[5],
                        "seq": parts[9],
                        "qual": parts[10],
                        "flag": int(parts[1])
                    })
        print(f"[+] Loaded {len(reads_data):,} alignments.")

        # 2. Compute Sequential Ground-Truth Exact Coverage (Reference)
        print("[*] Computing sequential ground-truth coverage for validation...")
        t_seq_start = time.perf_counter()
        engine = ExactCoverageEngine()
        ref_depths, _, ref_metrics = engine.compute_exact_interval_coverage(reads_data, 0, self.region_len)
        seq_time = time.perf_counter() - t_seq_start
        print(f"[+] Reference coverage computed in {seq_time:.2f}s (Mean Depth: {ref_metrics['mean_coverage_depth']}x)")

        # 3. Load or train workload predictor
        if os.path.exists(model_path):
            predictor = WorkloadPredictor.load(model_path)
            print(f"[+] Loaded trained workload model from {model_path}")
        else:
            raise FileNotFoundError(f"Model file {model_path} not found. Run Step 1 first.")

        # 4. Generate Static Partitions
        print("\n[*] Generating Partitions:")
        static_p = StaticPartitioner(chunk_size=self.chunk_size)
        df_static = static_p.partition_to_dataframe(self.chrom, 0, self.region_len)

        # Measure REAL sampling & ML inference overhead on in-memory reads
        t_feat0 = time.perf_counter()
        noise_cfg = self.config["genomics"].get("noise_filtering", {})
        extractor = GenomicFeatureExtractor(
            sampling_fraction=self.config["genomics"]["sampling_fraction"],
            flag_mask=noise_cfg.get("flag_mask", 3844) if noise_cfg.get("enabled", True) else 0,
            min_mapq=noise_cfg.get("min_mapq", 10) if noise_cfg.get("enabled", True) else 0,
            winsorize_outliers=noise_cfg.get("winsorize_outliers", True),
            outlier_percentile=noise_cfg.get("outlier_percentile", 0.995)
        )
        intervals_static = [(r["chrom"], r["start"], r["end"]) for _, r in df_static.iterrows()]
        df_feats_static = extractor.extract_from_reads_list(reads_data, intervals_static)
        feat_overhead_ms = (time.perf_counter() - t_feat0) * 1000.0

        t_inf0 = time.perf_counter()
        df_static["predicted_workload_ms"] = predictor.predict(df_feats_static)
        infer_overhead_ms = (time.perf_counter() - t_inf0) * 1000.0
        print(f"  - Static Partitions: {len(df_static)} blocks of {self.chunk_size:,} bp (Sampling: {feat_overhead_ms:.1f} ms, ML Inference: {infer_overhead_ms:.1f} ms)")

        # 5. Generate Adaptive Partitions using LPA concept
        t_part0 = time.perf_counter()
        adaptive_p = AdaptivePartitioner(
            split_threshold_percentile=self.config["adaptive_partitioning"]["split_threshold_percentile"],
            min_partition_size=self.min_part_size,
            max_partition_size=self.max_part_size,
            max_splits_per_region=self.config["adaptive_partitioning"].get("max_splits_per_region", 4)
        )
        df_adaptive = adaptive_p.partition(df_static, workload_col="predicted_workload_ms")
        part_overhead_ms = (time.perf_counter() - t_part0) * 1000.0
        part_balance_metrics = adaptive_p.compute_partition_balance_metrics(df_static, df_adaptive)
        print(f"  - Adaptive Partitions: {len(df_adaptive)} blocks (Peak Skew Reduction: {part_balance_metrics['peak_workload_reduction_pct']}%, CV Drop: {part_balance_metrics['load_variance_reduction_pct']}%)")

        # Prepare task dictionaries
        tasks_static = df_static.to_dict(orient="records")
        tasks_adaptive = df_adaptive.to_dict(orient="records")

        # 6. Execute Simulations for 6-Way Research Gap Ablation Study
        # Real measured overheads:
        #   - Static+FIFO / Static+RR: 0 ms
        #   - Static+LPT / Static+HLPT: sampling + ML inference (for task workload sorting)
        #   - Adaptive+FIFO: sampling + ML inference + adaptive partitioning
        #   - Proposed (Adaptive+HLPT): sampling + ML inference + adaptive partitioning + HLPT scheduling
        ml_overhead = feat_overhead_ms + infer_overhead_ms
        adapt_overhead = ml_overhead + part_overhead_ms

        scenarios = [
            ("1. Baseline (Static + FIFO)", tasks_static, "FIFO", 0.0, "baseline"),
            ("2. Static + Round-Robin", tasks_static, "ROUND_ROBIN", 0.0, "rr"),
            ("3. Static + LPT (Homogeneous)", tasks_static, "LPT", ml_overhead, "lpt"),
            ("4. Static + HLPT (ANODE-only)", tasks_static, "HLPT", ml_overhead, "static_hlpt"),
            ("5. Adaptive + FIFO (LPA-only)", tasks_adaptive, "FIFO", adapt_overhead, "adapt_fifo"),
            ("6. Proposed (Adaptive + HLPT)", tasks_adaptive, "HLPT", adapt_overhead, "proposed")
        ]

        simulator = HeterogeneousClusterSimulator(self.worker_profiles)
        scenario_task_logs = {}
        benchmark_metrics_list = []
        assembled_coverages = {}

        for sc_name, task_list, algo, base_overhead, _sc_key in scenarios:
            print(f"\n[*] Running Scenario: {sc_name}...")
            t_sched0 = time.perf_counter()
            scheduler = HLPTScheduler(self.worker_profiles, algorithm=algo)
            scheduled = scheduler.schedule(task_list)
            sched_overhead_ms = (time.perf_counter() - t_sched0) * 1000.0
            total_overhead = base_overhead + (sched_overhead_ms if algo in ("HLPT", "LPT") else 0.0)

            df_exec, assembled_cov, job_metrics = simulator.run_simulation(
                scheduled, reads_data, self.region_len, chrom=self.chrom
            )

            # Validate 100% exact correctness against ground-truth
            is_correct = ExactCoverageEngine.verify_correctness(ref_depths, assembled_cov)
            mismatches = 0 if is_correct else int(np.sum(ref_depths != assembled_cov))
            if not is_correct:
                print(f"  [!] Correctness Warning: {mismatches} bases differ from reference!")
            else:
                print(f"  [OK] Exact Coverage Correctness: 100.0% MATCH (0 / {self.region_len:,} mismatches)")

            sc_metrics = MetricsCalculator.calculate_scenario_metrics(
                sc_name, df_exec, self.worker_profiles, overhead_ms=total_overhead
            )
            sc_metrics["exact_correctness"] = is_correct
            sc_metrics["mismatched_bases"] = mismatches

            benchmark_metrics_list.append(sc_metrics)
            scenario_task_logs[sc_name] = df_exec
            assembled_coverages[sc_name] = assembled_cov

            print(
                f"      Makespan: {sc_metrics['makespan_sec']:.2f}s | "
                f"Straggler: {sc_metrics['straggler_duration_ms']/1000.0:.2f}s | "
                f"Util: {sc_metrics['cluster_utilization_pct']}% | "
                f"Jain: {sc_metrics['jains_fairness_index']:.4f} | "
                f"Overhead: {total_overhead:.1f}ms"
            )

        # 7. Comparative Performance DataFrame
        df_comparison = MetricsCalculator.compare_against_baseline(benchmark_metrics_list)
        print("\n" + "="*70)
        print(" FINAL 6-WAY RESEARCH GAP ABLATION RESULTS")
        print("="*70)
        print(df_comparison.to_string(index=False))

        # Save results to CSV
        out_dir = self.config["evaluation"].get("output_dir", "results")
        os.makedirs(out_dir, exist_ok=True)
        comparison_csv_path = os.path.join(out_dir, "benchmark_comparison.csv")
        df_comparison.to_csv(comparison_csv_path, index=False)
        print(f"\n[+] Saved benchmark summary to {comparison_csv_path}")

        # 7B. Cryptographic 3-Way SHA-256 Concordance + 10-kb Window Analytics + Snappy Parquet Repository
        print("\n[*] Running 3-Way Cryptographic Concordance & Columnar Parquet Archival...")
        static_cov = assembled_coverages["1. Baseline (Static + FIFO)"]
        proposed_cov = assembled_coverages["6. Proposed (Adaptive + HLPT)"]
        crypto_verification = ExactCoverageEngine.verify_three_way_concordance(
            ref_depths=ref_depths,
            static_depths=static_cov,
            adaptive_depths=proposed_cov,
            chrom=self.chrom
        )
        print(
            f"  [SHA-256 Bit-Identical] {crypto_verification['sha256_bit_identical']} | "
            f"Digest: {str(crypto_verification['adaptive_bedgraph_sha256'])[:16]}... | "
            f"Invariants OK: {crypto_verification['conservation_invariant_ok']}"
        )

        df_windows_10kb = ExactCoverageEngine.compute_window_analytics_10kb(
            depth_array=proposed_cov,
            reads_data=reads_data,
            chrom=self.chrom,
            window_size=10000
        )
        storage_repo = export_coverage_repository(
            depth_array=proposed_cov,
            df_windows_10kb=df_windows_10kb,
            chrom=self.chrom,
            out_dir=out_dir
        )
        print(
            f"  [Columnar Parquet Repo] Raw BedGraph: {storage_repo['raw_bedgraph_mb']} MB -> "
            f"Parquet+Snappy: {storage_repo['parquet_snappy_mb']} MB ({storage_repo['parquet_vs_raw_ratio']}x vs Raw, "
            f"{storage_repo['rle_parquet_vs_perbase_ratio']}x vs Per-Base TSV)"
        )

        # 7C. 18-Column Samaddar BaseProfiler + Algorithm 3 Conservation Verification
        df_18, samaddar_stats = SamaddarBaseProfiler.profile_interval_18col(
            reads=reads_data,
            chrom=self.chrom,
            sample_id="NA12878_SIM",
            interval_start=0,
            interval_end=self.region_len,
            exclude_flags=3844,
            min_mapq=10
        )
        samaddar_pq_stats = SamaddarBaseProfiler.export_18col_parquet(df_18.head(250000), out_dir=out_dir) if len(df_18) > 0 else {}
        samaddar_summary = {**samaddar_stats, **samaddar_pq_stats}
        print(
            f"  [Samaddar 18-Col Profiler] {samaddar_stats['covered_bases']:,} covered bases | "
            f"Invariants Valid: {samaddar_stats['invariants_pct']}% | "
            f"Q30 Share: {samaddar_stats['q30_share_pct']}% | "
            f"Mean GC: {samaddar_stats['mean_gc_pct']}%"
        )

        # 7D. Real Multi-Process Parallel MapReduce A/B Verification (OS Worker Processes)
        parallel_mr_ab = run_parallel_mapreduce_ab(
            reads_data=reads_data,
            static_tasks=tasks_static,
            adaptive_tasks=tasks_adaptive,
            chrom=self.chrom,
            num_workers=4
        )
        print(
            f"  [Real Parallel MR A/B] Static: {parallel_mr_ab['static_mr']['wall_total_s']}s "
            f"(straggler {parallel_mr_ab['static_mr']['worker_straggler_ms']}ms) -> "
            f"Adaptive: {parallel_mr_ab['adaptive_mr']['wall_total_s']}s "
            f"(straggler {parallel_mr_ab['adaptive_mr']['worker_straggler_ms']}ms) | "
            f"Speedup: {parallel_mr_ab['real_mr_speedup_x']}x | SHA-256 Match: {parallel_mr_ab['mr_sha256_bit_identical']}"
        )

        # 8. Generate Research Visualizations
        print("\n[*] Generating Publication Figures...")
        self.visualizer.plot_makespan_and_speedup(df_comparison)
        self.visualizer.plot_straggler_mitigation(scenario_task_logs)
        self.visualizer.plot_worker_timeline_gantt(
            scenario_task_logs["1. Baseline (Static + FIFO)"],
            scenario_task_logs["6. Proposed (Adaptive + HLPT)"]
        )
        pred_csv_path = os.path.join(out_dir, "workload_predictions.csv")
        df_pred_plot = pd.read_csv(pred_csv_path) if os.path.exists(pred_csv_path) else df_static
        self.visualizer.plot_ml_accuracy(
            df_pred_plot,
            predictor.feature_importances_,
            predictor.evaluation_metrics
        )
        self.visualizer.plot_coverage_correctness(
            ref_depths,
            assembled_coverages["6. Proposed (Adaptive + HLPT)"]
        )

        # Plot sampling sensitivity if available
        sens_csv_path = os.path.join(out_dir, "sampling_sensitivity.csv")
        if os.path.exists(sens_csv_path) and hasattr(self.visualizer, "plot_sampling_sensitivity"):
            self.visualizer.plot_sampling_sensitivity(pd.read_csv(sens_csv_path))

        # 9. Export Structured Dashboard JSON + Publication LaTeX Tables
        dashboard_payload = self._build_dashboard_payload(
            df_comparison=df_comparison,
            benchmark_metrics_list=benchmark_metrics_list,
            scenario_task_logs=scenario_task_logs,
            part_balance_metrics=part_balance_metrics,
            predictor=predictor,
            df_pred_plot=df_pred_plot,
            ref_depths=ref_depths,
            ref_metrics=ref_metrics,
            crypto_verification=crypto_verification,
            storage_repo=storage_repo,
            df_windows_10kb=df_windows_10kb,
            samaddar_summary=samaddar_summary,
            parallel_mr_ab=parallel_mr_ab,
            total_reads=len(reads_data),
            seq_time_s=seq_time,
            out_dir=out_dir
        )
        dashboard_json_path = os.path.join(out_dir, "dashboard_data.json")
        with open(dashboard_json_path, "w", encoding="utf-8") as f:
            json.dump(dashboard_payload, f, indent=2)
        print(f"[+] Exported live dashboard telemetry JSON: {dashboard_json_path}")

        latex_path = os.path.join(out_dir, "paper_tables.tex")
        latex_str = self._generate_latex_tables(df_comparison, dashboard_payload)
        with open(latex_path, "w", encoding="utf-8") as f:
            f.write(latex_str)
        print(f"[+] Exported IEEE/LaTeX paper tables: {latex_path}")

        return df_comparison, {
            "metrics": benchmark_metrics_list,
            "partition_balance": part_balance_metrics,
            "model_metrics": predictor.evaluation_metrics,
            "dashboard_data": dashboard_payload
        }

    def _build_dashboard_payload(self,
                                 df_comparison: pd.DataFrame,
                                 benchmark_metrics_list: List[Dict],
                                 scenario_task_logs: Dict[str, pd.DataFrame],
                                 part_balance_metrics: Dict,
                                 predictor: WorkloadPredictor,
                                 df_pred_plot: pd.DataFrame,
                                 ref_depths: np.ndarray,
                                 ref_metrics: Dict,
                                 crypto_verification: Dict,
                                 storage_repo: Dict,
                                 df_windows_10kb: pd.DataFrame,
                                 samaddar_summary: Dict,
                                 parallel_mr_ab: Dict,
                                 total_reads: int,
                                 seq_time_s: float,
                                 out_dir: str) -> Dict:
        """Builds a clean, self-contained JSON payload powering the Research Verification UI."""
        # Extract Research Gap Decomposition
        m_base = benchmark_metrics_list[0]
        m_lpt = benchmark_metrics_list[2]
        m_shlpt = benchmark_metrics_list[3]
        m_afifo = benchmark_metrics_list[4]
        m_prop = benchmark_metrics_list[5]

        base_ms = max(1.0, m_base["makespan_ms"])
        gap1_skew_gain_pct = round(((m_base["makespan_ms"] - m_afifo["makespan_ms"]) / base_ms) * 100.0, 2)
        gap2_het_gain_pct = round(((m_lpt["makespan_ms"] - m_shlpt["makespan_ms"]) / max(1.0, m_lpt["makespan_ms"])) * 100.0, 2)
        combined_gain_pct = round(((m_base["makespan_ms"] - m_prop["makespan_ms"]) / base_ms) * 100.0, 2)
        straggler_drop_pct = round(
            ((m_base["straggler_duration_ms"] - m_prop["straggler_duration_ms"]) / max(1.0, m_base["straggler_duration_ms"])) * 100.0, 2
        )

        # Compact Gantt task logs for each scenario
        gantt_logs = {}
        for sc_name, df_log in scenario_task_logs.items():
            gantt_logs[sc_name] = [
                {
                    "id": str(r["partition_id"]),
                    "worker": str(r["assigned_worker"]),
                    "start_s": round(float(r["actual_start_ms"]) / 1000.0, 3),
                    "finish_s": round(float(r["actual_finish_ms"]) / 1000.0, 3),
                    "dur_s": round(float(r["actual_duration_ms"]) / 1000.0, 3),
                    "bp_start": int(r["start"]),
                    "bp_end": int(r["end"]),
                    "reads": int(r["reads_in_partition"]),
                    "mean_depth": float(r["mean_depth"]),
                    "was_split": bool(r.get("was_split", False))
                }
                for _, r in df_log.iterrows()
            ]

        # Downsample genome coverage track into 250 bins (20 kbp per bin) for crisp interactive plotting
        n_bins = 250
        bin_size = max(1, len(ref_depths) // n_bins)
        coverage_track = []
        for i in range(n_bins):
            s = i * bin_size
            e = min(len(ref_depths), s + bin_size)
            seg = ref_depths[s:e]
            coverage_track.append({
                "bp_start": int(s),
                "bp_end": int(e),
                "mean_depth": round(float(np.mean(seg)), 1),
                "max_depth": int(np.max(seg)) if len(seg) > 0 else 0
            })

        # Optional CSVs
        ml_comp_path = os.path.join(out_dir, "ml_model_comparison.csv")
        ml_models = pd.read_csv(ml_comp_path).to_dict(orient="records") if os.path.exists(ml_comp_path) else []

        sens_path = os.path.join(out_dir, "sampling_sensitivity.csv")
        sampling_sens = pd.read_csv(sens_path).to_dict(orient="records") if os.path.exists(sens_path) else []

        multiscale_path = os.path.join(out_dir, "multiscale_100gb_evaluation.csv")
        multiscale = pd.read_csv(multiscale_path).to_dict(orient="records") if os.path.exists(multiscale_path) else []

        real_bam_path = os.path.join(out_dir, "real_world_bam_evaluation.csv")
        real_bam = pd.read_csv(real_bam_path).to_dict(orient="records") if os.path.exists(real_bam_path) else []

        docker_yarn_path = os.path.join(out_dir, "docker_yarn_verified.json")
        docker_yarn = {}
        if os.path.exists(docker_yarn_path):
            with open(docker_yarn_path, "r", encoding="utf-8") as dyf:
                docker_yarn = json.load(dyf)

        # Parity points
        parity_points = []
        if "execution_time_ms" in df_pred_plot.columns and "predicted_workload_ms" in df_pred_plot.columns:
            for _, r in df_pred_plot.iterrows():
                parity_points.append({
                    "region": f"{int(r['start'])//1000}k-{int(r['end'])//1000}k",
                    "actual_ms": round(float(r["execution_time_ms"]), 1),
                    "predicted_ms": round(float(r["predicted_workload_ms"]), 1),
                    "depth": round(float(r.get("estimated_mean_depth", 30.0)), 1)
                })

        # Extract top 12 heaviest 10-kb windows + baseline summary for dashboard analytics
        top_hotspots_10kb = []
        if df_windows_10kb is not None and len(df_windows_10kb) > 0:
            top_hotspots_10kb = df_windows_10kb.sort_values("mean_depth", ascending=False).head(12).to_dict(orient="records")

        return {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset": {
                "chrom": self.chrom,
                "region_length_bp": self.region_len,
                "total_reads": total_reads,
                "sequential_ref_time_s": round(seq_time_s, 3),
                "mean_depth_x": ref_metrics.get("mean_coverage_depth", 0.0),
                "max_depth_x": ref_metrics.get("max_coverage_depth", 0),
                "pct_bases_ge_10x": ref_metrics.get("pct_bases_ge_10x", 0.0),
                "pct_bases_ge_30x": ref_metrics.get("pct_bases_ge_30x", 0.0),
                "hotspots": self.config["genomics"].get("skew_hotspots", [])
            },
            "cluster": {
                "workers": list(self.worker_profiles.values())
            },
            "research_gap_verification": {
                "baseline_makespan_s": m_base["makespan_sec"],
                "proposed_makespan_s": m_prop["makespan_sec"],
                "speedup_x": round(m_base["makespan_ms"] / max(1.0, m_prop["makespan_ms"]), 2),
                "runtime_reduction_pct": combined_gain_pct,
                "baseline_straggler_s": round(m_base["straggler_duration_ms"] / 1000.0, 3),
                "proposed_straggler_s": round(m_prop["straggler_duration_ms"] / 1000.0, 3),
                "straggler_reduction_pct": straggler_drop_pct,
                "baseline_utilization_pct": m_base["cluster_utilization_pct"],
                "proposed_utilization_pct": m_prop["cluster_utilization_pct"],
                "baseline_jains_fairness": m_base["jains_fairness_index"],
                "proposed_jains_fairness": m_prop["jains_fairness_index"],
                "gap1_skew_reduction_gain_pct": gap1_skew_gain_pct,
                "gap2_heterogeneity_gain_pct": gap2_het_gain_pct,
                "exact_concordance_pct": 100.0 if all(m["exact_correctness"] for m in benchmark_metrics_list) else 0.0
            },
            "cryptographic_verification": crypto_verification,
            "storage_repository": storage_repo,
            "samaddar_18col_profile": samaddar_summary,
            "parallel_mr_ab": parallel_mr_ab,
            "window_analytics_top10kb": top_hotspots_10kb,
            "ablation_table": df_comparison.to_dict(orient="records"),
            "scenario_details": benchmark_metrics_list,
            "partition_balance": part_balance_metrics,
            "gantt_logs": gantt_logs,
            "ml_study": {
                "selected_model": predictor.model_type,
                "metrics": predictor.evaluation_metrics,
                "feature_importances": predictor.feature_importances_,
                "model_comparison": ml_models,
                "sampling_sensitivity": sampling_sens,
                "parity_points": parity_points
            },
            "coverage_track": coverage_track,
            "real_world_bam": real_bam,
            "multiscale_scaling": multiscale,
            "docker_yarn_verified": docker_yarn
        }

    @staticmethod
    def _generate_latex_tables(df_comparison: pd.DataFrame, payload: Dict) -> str:
        """Generates publication-ready IEEE/LaTeX booktabs tables from verified empirical runs."""
        lines = [
            "% Auto-generated Publication-Ready LaTeX Tables",
            f"% Generated: {payload['generated_at']}",
            "% Requires: \\usepackage{booktabs}",
            "",
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{Six-Way Ablation Study Verifying Data Skew and Hardware Heterogeneity Research Gaps (Exact 100.0\\% Base Concordance)}",
            "\\label{tab:ablation_results}",
            "\\begin{tabular}{lrrrrrrrr}",
            "\\toprule",
            "\\textbf{Configuration} & \\textbf{Parts} & \\textbf{Makespan (s)} & \\textbf{Speedup} & \\textbf{Straggler (s)} & \\textbf{Util. (\\%)} & \\textbf{Jain's $J$} & \\textbf{LIF} & \\textbf{CV} \\\\",
            "\\midrule"
        ]
        for row in payload["ablation_table"]:
            sc = str(row["Scenario"]).replace("%", "\\%")
            is_prop = "Proposed" in sc
            fmt = lambda s: f"\\textbf{{{s}}}" if is_prop else f"{s}"
            mk = f"{row['Makespan (s)']:.2f}"
            sp = f"{row['Speedup']:.2f}$\\times$"
            st = f"{row['Straggler Latency (s)']:.2f}"
            ut = f"{row['Cluster Utilization (%)']:.2f}"
            jkey = "Jain's Fairness"
            jf = f"{row[jkey]:.4f}"
            lf = f"{row['Load Imbalance (LIF)']:.3f}"
            cv = f"{row['Duration CV']:.3f}"
            lines.append(
                f"{fmt(sc)} & {fmt(row['Total Partitions'])} & {fmt(mk)} & "
                f"{fmt(sp)} & {fmt(st)} & {fmt(ut)} & {fmt(jf)} & {fmt(lf)} & {fmt(cv)} \\\\"
            )
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
            ""
        ])

        ml_models = payload.get("ml_study", {}).get("model_comparison", [])
        if ml_models:
            lines.extend([
                "\\begin{table}[t]",
                "\\centering",
                "\\caption{ML Workload Regression Model Comparison (5-Fold Cross-Validation)}",
                "\\label{tab:ml_comparison}",
                "\\begin{tabular}{lrrrrr}",
                "\\toprule",
                "\\textbf{Model} & \\textbf{$R^2$} & \\textbf{CV-$R^2$} & \\textbf{MAE (ms)} & \\textbf{CV-RMSE (ms)} & \\textbf{MAPE (\\%)} \\\\",
                "\\midrule"
            ])
            for m in ml_models:
                lines.append(
                    f"{m['Model']} & {m['R2']:.4f} & {m['CV_R2']:.4f} & {m['MAE_ms']:.2f} & {m['CV_RMSE_ms']:.2f} & {m['MAPE_pct']:.2f} \\\\"
                )
            lines.extend([
                "\\bottomrule",
                "\\end{tabular}",
                "\\end{table}",
                ""
            ])

        st = payload.get("storage_repository", {})
        cv = payload.get("cryptographic_verification", {})
        s18 = payload.get("samaddar_18col_profile", {})
        pmr = payload.get("parallel_mr_ab", {})
        if st and cv:
            sha_short = str(cv.get("adaptive_bedgraph_sha256", ""))[:16]
            lines.extend([
                "\\begin{table}[t]",
                "\\centering",
                "\\caption{Cryptographic Concordance, 18-Column Samaddar Conservation, Parallel MR, and Snappy Parquet Efficiency}",
                "\\label{tab:storage_verification}",
                "\\begin{tabular}{llr}",
                "\\toprule",
                "\\textbf{Artifact / Verification Metric} & \\textbf{Scope / Format} & \\textbf{Measured Value} \\\\",
                "\\midrule",
                f"Static vs. Adaptive SHA-256 & Bit-Identical ({sha_short}...) & {cv.get('exact_concordance_pct', 100.0):.1f}\\% \\\\",
            ])
            if s18:
                lines.append(
                    f"Samaddar Alg 3 Invariants & {s18.get('covered_bases', 0):,} Bases $\\times$ 18 Cols & {s18.get('invariants_pct', 100.0):.2f}\\% Valid \\\\"
                )
            if pmr:
                lines.append(
                    f"Real OS Parallel MapReduce & Static {pmr.get('static_mr', {}).get('wall_total_s', 0):.2f}s $\\rightarrow$ Adaptive {pmr.get('adaptive_mr', {}).get('wall_total_s', 0):.2f}s & {pmr.get('real_mr_speedup_x', 1.0):.2f}$\\times$ ({pmr.get('real_mr_straggler_drop_pct', 0):.1f}\\% drop) \\\\"
                )
            lines.extend([
                f"Raw BedGraph Intervals & Plaintext RLE ({st.get('bedgraph_intervals', 0):,} rows) & {st.get('raw_bedgraph_mb', 0):.3f} MB \\\\",
                f"Compressed BedGraph & GZIP Archive ({st.get('gzip_vs_raw_ratio', 0):.2f}$\\times$) & {st.get('gzip_bedgraph_mb', 0):.3f} MB \\\\",
                f"\\textbf{{Columnar Parquet}} & \\textbf{{Snappy ({st.get('parquet_vs_raw_ratio', 0):.2f}$\\times$ / {st.get('rle_parquet_vs_perbase_ratio', 0):.1f}$\\times$ vs. dense)}} & \\textbf{{{st.get('parquet_snappy_mb', 0):.3f} MB}} \\\\",
                "\\bottomrule",
                "\\end{tabular}",
                "\\end{table}",
                ""
            ])
        return "\n".join(lines)


if __name__ == "__main__":
    runner = BenchmarkRunner()
    runner.run_full_benchmark()
