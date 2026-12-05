#!/usr/bin/env python3
"""
Research API & Web Dashboard Server for Genomic BAM Coverage on Heterogeneous Hadoop.
Serves web_dashboard.html plus live JSON API endpoints backed by the real Python
ML WorkloadPredictor, AdaptivePartitioner, WorkerProfiler, HLPTScheduler, and MetricsCalculator.
"""

import json
import os
import sys
import webbrowser
import http.server
import socketserver
from urllib.parse import urlparse

import numpy as np
import pandas as pd

PORT = 8080
DIRECTORY = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIRECTORY)
sys.path.insert(0, os.path.join(DIRECTORY, "src"))

from src.step1_workload_prediction.predictor_model import WorkloadPredictor
from src.step2_adaptive_partitioning.adaptive_partitioner import AdaptivePartitioner
from src.step3_heterogeneity_scheduling.worker_profiler import WorkerProfiler
from src.step3_heterogeneity_scheduling.hlpt_scheduler import HLPTScheduler
from src.step5_evaluation.metrics_calculator import MetricsCalculator

_CACHED_PREDICTOR = None


def get_predictor():
    global _CACHED_PREDICTOR
    model_path = os.path.join(DIRECTORY, "results", "workload_model.joblib")
    if _CACHED_PREDICTOR is None and os.path.exists(model_path):
        _CACHED_PREDICTOR = WorkloadPredictor.load(model_path)
    return _CACHED_PREDICTOR


def run_live_what_if_simulation(params: dict) -> dict:
    """
    Runs a live Python simulation across Static+FIFO, Static+LPT, Static+HLPT,
    Adaptive+FIFO, and Proposed (Adaptive+HLPT) using custom cluster heterogeneity
    and genomic skew parameters.
    """
    workers_input = params.get("workers", [
        {"id": "worker_node_1", "capacity_factor": 1.8, "cores": 8},
        {"id": "worker_node_2", "capacity_factor": 1.2, "cores": 4},
        {"id": "worker_node_3", "capacity_factor": 1.0, "cores": 4},
        {"id": "worker_node_4", "capacity_factor": 0.6, "cores": 2},
    ])
    skew_multiplier = float(params.get("skew_multiplier", 5.0))
    split_percentile = float(params.get("split_percentile", 75.0))
    max_splits = int(params.get("max_splits", 4))
    n_regions = int(params.get("n_regions", 50))
    chunk_size = 100000

    profiler = WorkerProfiler()
    worker_profiles = profiler.profile_from_cluster_config(workers_input)

    # Construct 50 genomic regions (5 Mbp) with 3 realistic hotspots scaled by skew_multiplier
    rng = np.random.default_rng(42)
    rows = []
    for i in range(n_regions):
        start = i * chunk_size
        end = start + chunk_size
        in_h1 = (800000 <= start < 1400000)
        in_h2 = (2500000 <= start < 3100000)
        in_h3 = (4200000 <= start < 4600000)
        mult = 1.0
        if in_h1:
            mult = skew_multiplier
        elif in_h2:
            mult = max(1.0, skew_multiplier * 0.8)
        elif in_h3:
            mult = skew_multiplier * 1.2

        base_reads = 20000 * mult
        cigar_comp = 0.65 if mult > 1.5 else 0.15
        true_wl = 5.0 + base_reads * 0.08 + cigar_comp * 120.0 * (1.0 + cigar_comp) + chunk_size * 0.0001
        pred_wl = true_wl * float(rng.normal(1.0, 0.04))
        rows.append({
            "partition_id": f"static_{i:04d}",
            "chrom": "chr1",
            "start": start,
            "end": end,
            "span": chunk_size,
            "predicted_workload_ms": round(max(10.0, pred_wl), 2),
            "true_workload_ms": round(max(10.0, true_wl), 2),
            "mean_depth": round(30.0 * mult, 1),
            "was_split": False
        })

    df_static = pd.DataFrame(rows)
    adaptive_p = AdaptivePartitioner(
        split_threshold_percentile=split_percentile,
        min_partition_size=20000,
        max_partition_size=250000,
        max_splits_per_region=max_splits
    )
    df_adaptive = adaptive_p.partition(df_static, workload_col="predicted_workload_ms")
    # Map proportional true workload to adaptive sub-partitions
    parent_true = {f"chr1:{r['start']}-{r['end']}": r["true_workload_ms"] for _, r in df_static.iterrows()}
    parent_depth = {f"chr1:{r['start']}-{r['end']}": r["mean_depth"] for _, r in df_static.iterrows()}
    df_adaptive["true_workload_ms"] = [
        round(parent_true.get(r["parent_region"], r["predicted_workload_ms"]) / max(1, int(r["split_factor"])), 2)
        for _, r in df_adaptive.iterrows()
    ]
    df_adaptive["mean_depth"] = [parent_depth.get(r["parent_region"], 30.0) for _, r in df_adaptive.iterrows()]

    configs = [
        ("1. Baseline (Static + FIFO)", df_static.to_dict(orient="records"), "FIFO", 0.0),
        ("2. Static + Round-Robin", df_static.to_dict(orient="records"), "ROUND_ROBIN", 0.0),
        ("3. Static + LPT (Homogeneous)", df_static.to_dict(orient="records"), "LPT", 18.0),
        ("4. Static + HLPT (ANODE-only)", df_static.to_dict(orient="records"), "HLPT", 20.0),
        ("5. Adaptive + FIFO (LPA-only)", df_adaptive.to_dict(orient="records"), "FIFO", 30.0),
        ("6. Proposed (Adaptive + HLPT)", df_adaptive.to_dict(orient="records"), "HLPT", 35.0),
    ]

    metrics_list = []
    gantt_logs = {}
    for name, tasks, algo, overhead in configs:
        sched = HLPTScheduler(worker_profiles, algorithm=algo).schedule(tasks)
        # Re-evaluate actual execution using true_workload_ms
        w_time = {w: 0.0 for w in worker_profiles}
        exec_rows = []
        for t in sorted(sched, key=lambda x: x["scheduled_start_time_ms"]):
            w = t["assigned_worker"]
            cap = worker_profiles[w]["capacity_factor"]
            dur = float(t["true_workload_ms"]) / max(0.01, cap)
            st = w_time[w]
            ft = st + dur
            w_time[w] = ft
            row = dict(t)
            row.update({
                "actual_start_ms": round(st, 2),
                "actual_finish_ms": round(ft, 2),
                "actual_duration_ms": round(dur, 2)
            })
            exec_rows.append(row)
        df_exec = pd.DataFrame(exec_rows)
        sc_m = MetricsCalculator.calculate_scenario_metrics(name, df_exec, worker_profiles, overhead_ms=overhead)
        metrics_list.append(sc_m)
        gantt_logs[name] = [
            {
                "id": str(r["partition_id"]),
                "worker": str(r["assigned_worker"]),
                "start_s": round(float(r["actual_start_ms"]) / 1000.0, 3),
                "finish_s": round(float(r["actual_finish_ms"]) / 1000.0, 3),
                "dur_s": round(float(r["actual_duration_ms"]) / 1000.0, 3),
                "bp_start": int(r["start"]),
                "bp_end": int(r["end"]),
                "mean_depth": float(r["mean_depth"]),
                "was_split": bool(r.get("was_split", False))
            }
            for _, r in df_exec.iterrows()
        ]

    df_comp = MetricsCalculator.compare_against_baseline(metrics_list)
    return {
        "worker_profiles": list(worker_profiles.values()),
        "ablation_table": df_comp.to_dict(orient="records"),
        "scenario_details": metrics_list,
        "gantt_logs": gantt_logs,
        "partition_balance": adaptive_p.compute_partition_balance_metrics(df_static, df_adaptive)
    }


class ResearchAPIHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def _send_json(self, data: dict, status: int = 200):
        raw = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/results":
            data_path = os.path.join(DIRECTORY, "results", "dashboard_data.json")
            if os.path.exists(data_path):
                with open(data_path, "r", encoding="utf-8") as f:
                    self._send_json(json.load(f))
            else:
                self._send_json({"error": "dashboard_data.json not found. Run python run_pipeline.py first."}, 404)
            return

        if parsed.path == "/api/export/latex":
            tex_path = os.path.join(DIRECTORY, "results", "paper_tables.tex")
            if os.path.exists(tex_path):
                with open(tex_path, "r", encoding="utf-8") as f:
                    raw = f.read().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Disposition", "attachment; filename=paper_tables.tex")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self._send_json({"error": "paper_tables.tex not found."}, 404)
            return

        super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            payload = json.loads(body)
        except Exception:
            self._send_json({"error": "Invalid JSON body"}, 400)
            return

        if parsed.path == "/api/predict":
            pred = get_predictor()
            if pred is None:
                self._send_json({"error": "Trained model not found. Run python run_pipeline.py first."}, 404)
                return
            span = float(payload.get("region_span", 100000))
            reads = float(payload.get("sampled_read_count", 20000))
            depth = float(payload.get("estimated_mean_depth", 30.0))
            cigar = float(payload.get("cigar_mismatch_rate", 0.01))
            indel = float(payload.get("indel_frequency", 0.15))
            mapq = float(payload.get("mean_mapq", 55.0))
            gc = float(payload.get("gc_content", 0.45))

            df_in = pd.DataFrame([{
                "sampled_read_count": reads,
                "read_density": reads / max(1.0, span),
                "estimated_mean_depth": depth,
                "cigar_mismatch_rate": cigar,
                "indel_frequency": indel,
                "mean_mapq": mapq,
                "gc_content": gc,
                "region_span": span
            }])
            predicted_ms = float(pred.predict(df_in)[0])
            # Recommend split factor relative to baseline median (~1650 ms)
            median_ref = 1650.0
            split_factor = 1 if predicted_ms < 2200 else int(min(4, max(2, np.ceil(predicted_ms / median_ref))))
            self._send_json({
                "predicted_workload_ms": round(predicted_ms, 2),
                "recommended_splits": split_factor,
                "model_type": pred.model_type,
                "severity": "Severe Hotspot" if split_factor >= 4 else ("Moderate Skew" if split_factor >= 2 else "Normal Workload")
            })
            return

        if parsed.path == "/api/simulate":
            try:
                result = run_live_what_if_simulation(payload)
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)
            return

        self._send_json({"error": "Unknown API endpoint"}, 404)


def main():
    url = f"http://localhost:{PORT}/web_dashboard.html"
    print("\n" + "=" * 72)
    print("  GENOMIC BAM COVERAGE ON HADOOP - RESEARCH VERIFICATION STUDIO")
    print("=" * 72)
    print(f"[*] Serving workspace from: {DIRECTORY}")
    print(f"[*] Dashboard URL:          {url}")
    print("[*] Live API Endpoints:     /api/results | /api/predict | /api/simulate | /api/export/latex")
    print("[*] Press Ctrl + C to stop the server.\n")

    if "--no-browser" not in sys.argv:
        webbrowser.open(url)

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), ResearchAPIHandler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[+] Web server stopped.")


if __name__ == "__main__":
    main()
