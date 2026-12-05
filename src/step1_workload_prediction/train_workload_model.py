"""
Training Pipeline for Genomic Workload Prediction.
Trains Random Forest and Gradient Boosting models, evaluates MAE/RMSE/R2,
and outputs feature importance to validate the LPA-style methodology.
"""

import os
import yaml
import time
import numpy as np
import pandas as pd
from typing import Dict, Tuple

from .feature_extractor import GenomicFeatureExtractor
from .predictor_model import WorkloadPredictor


def simulate_ground_truth_runtime(df_features: pd.DataFrame) -> pd.DataFrame:
    """
    Simulates actual execution time (in ms) on a baseline worker node,
    modeling the real-world complexity of exact coverage computation:
    Runtime ~ a * read_count + b * (cigar_complexity * indels) + c * span + noise
    """
    df = df_features.copy()
    
    base_time = 5.0  # overhead in ms
    read_factor = 0.08  # time per read in ms
    cigar_factor = 120.0  # time spent parsing complex CIGAR indels/clips
    span_factor = 0.0001  # array allocation and iteration per base
    
    deterministic_time = (
        base_time
        + df["sampled_read_count"] * read_factor
        + df["cigar_mismatch_rate"] * cigar_factor * (1.0 + df["indel_frequency"])
        + df["region_span"] * span_factor
    )
    
    # Add realistic system noise (cache misses, GC, I/O jitter)
    noise = np.random.normal(0, np.maximum(2.0, deterministic_time * 0.06))
    df["execution_time_ms"] = np.maximum(5.0, deterministic_time + noise)
    
    return df


def run_training_pipeline(sam_path: str = "data/synthetic_alignments.sam",
                          bed_path: str = "data/test_regions.bed",
                          config_path: str = "config/default_config.yaml",
                          output_model_path: str = "results/workload_model.joblib") -> Tuple[WorkloadPredictor, pd.DataFrame]:
    """
    Executes the training and model comparison pipeline.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    print("\n" + "="*60)
    print(" STEP 1: GENOMIC WORKLOAD PREDICTION TRAINING")
    print(" Reference: Lai et al. (2025) - LPA Framework")
    print("="*60)

    # 1. Load BED intervals
    intervals = []
    with open(bed_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                intervals.append((parts[0], int(parts[1]), int(parts[2])))

    print(f"[*] Extracting features for {len(intervals)} genomic intervals from {sam_path}...")
    gen_cfg = config.get("genomics", {})
    noise_cfg = gen_cfg.get("noise_filtering", {})
    sampling_frac = gen_cfg.get("sampling_fraction", 0.05)
    
    extractor = GenomicFeatureExtractor(
        sampling_fraction=sampling_frac,
        flag_mask=noise_cfg.get("flag_mask", 3844) if noise_cfg.get("enabled", True) else 0,
        min_mapq=noise_cfg.get("min_mapq", 10) if noise_cfg.get("enabled", True) else 0,
        winsorize_outliers=noise_cfg.get("winsorize_outliers", True),
        outlier_percentile=noise_cfg.get("outlier_percentile", 0.995)
    )
    
    start_t = time.time()
    df_features = extractor.extract_from_sam_file(sam_path, intervals)
    extraction_time = time.time() - start_t
    print(f"[+] Feature extraction completed in {extraction_time:.2f} seconds (sampling fraction: {sampling_frac*100:.1f}%)")
    if noise_cfg.get("enabled", True):
        stats = extractor.noise_stats
        print(f"    [Noise Filter] Inspected: {stats['total_inspected']} | Passed: {stats['passed']} | Flag-filtered: {stats['flag_filtered']} | MAPQ-filtered: {stats['mapq_filtered']}")

    # 2. Add ground-truth profiled execution times
    df_dataset = simulate_ground_truth_runtime(df_features)

    # 3. Train and compare models: Linear Ridge vs Random Forest vs Gradient Boosting
    use_scaler = config.get("workload_prediction", {}).get("use_standard_scaler", True)
    print(f"\n[*] Evaluating ML models for workload prediction (5-fold CV, StandardScaler Pipeline: {use_scaler}):")
    
    n_est = config["workload_prediction"].get("rf_n_estimators", 100)
    m_depth = config["workload_prediction"].get("rf_max_depth", 12)

    candidates = [
        ("Ridge Regression (Linear Baseline)", WorkloadPredictor(model_type="linear_ridge", use_scaler=True)),
        ("Random Forest Regressor", WorkloadPredictor(model_type="random_forest", n_estimators=n_est, max_depth=m_depth, use_scaler=use_scaler)),
        ("HistGradientBoosting (CatBoost-style)", WorkloadPredictor(model_type="gradient_boosting", n_estimators=n_est, max_depth=m_depth, use_scaler=use_scaler)),
    ]

    model_rows = []
    best_predictor = None
    best_name = ""
    best_cv_rmse = float("inf")

    for label, cand in candidates:
        m = cand.train(df_dataset)
        print(f"  [{label:38s}] -> R²: {m['R2']:.4f} | CV-R²: {m['CV_R2']:.4f} | MAE: {m['MAE']:.2f} ms | CV-RMSE: {m['CV_RMSE']:.2f} ms | MAPE: {m['MAPE']:.2f}%")
        model_rows.append({
            "Model": label,
            "Model_Key": cand.model_type,
            "R2": m["R2"],
            "CV_R2": m["CV_R2"],
            "MAE_ms": m["MAE"],
            "RMSE_ms": m["RMSE"],
            "CV_RMSE_ms": m["CV_RMSE"],
            "MAPE_pct": m["MAPE"],
            "Inference_ms": m["Inference_ms"]
        })
        if m["CV_RMSE"] < best_cv_rmse:
            best_cv_rmse = m["CV_RMSE"]
            best_predictor = cand
            best_name = label

    os.makedirs("results", exist_ok=True)
    pd.DataFrame(model_rows).to_csv("results/ml_model_comparison.csv", index=False)
    print(f"\n[+] Selected Best Model (lowest 5-fold CV-RMSE): {best_name}")

    # 4. Sampling Fraction Sensitivity Analysis (1%, 2%, 5%, 10%)
    print("\n[*] Running Sampling Fraction Sensitivity Analysis (1%, 2%, 5%, 10%):")
    # Load reads once into memory so sensitivity timings reflect pure sampling + feature extraction
    reads_cache = []
    with open(sam_path, "r") as f:
        for line in f:
            if line.startswith("@"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 11:
                reads_cache.append({
                    "chrom": parts[2],
                    "flag": int(parts[1]),
                    "pos": int(parts[3]),
                    "mapq": int(parts[4]),
                    "cigar": parts[5],
                    "seq": parts[9]
                })

    sensitivity_rows = []
    for alpha in [0.01, 0.02, 0.05, 0.10]:
        t_s = time.perf_counter()
        ext_a = GenomicFeatureExtractor(
            sampling_fraction=alpha,
            seed=42,
            flag_mask=noise_cfg.get("flag_mask", 3844) if noise_cfg.get("enabled", True) else 0,
            min_mapq=noise_cfg.get("min_mapq", 10) if noise_cfg.get("enabled", True) else 0,
            winsorize_outliers=noise_cfg.get("winsorize_outliers", True),
            outlier_percentile=noise_cfg.get("outlier_percentile", 0.995)
        )
        df_a = ext_a.extract_from_reads_list(reads_cache, intervals)
        ext_ms = (time.perf_counter() - t_s) * 1000.0
        df_a["execution_time_ms"] = df_dataset["execution_time_ms"].values
        pred_a = WorkloadPredictor(model_type="random_forest", n_estimators=n_est, max_depth=m_depth, use_scaler=use_scaler)
        m_a = pred_a.train(df_a)
        sensitivity_rows.append({
            "sampling_pct": int(alpha * 100),
            "extraction_time_ms": round(ext_ms, 2),
            "R2": m_a["R2"],
            "CV_R2": m_a["CV_R2"],
            "MAE_ms": m_a["MAE"],
            "RMSE_ms": m_a["RMSE"],
            "MAPE_pct": m_a["MAPE"]
        })
        print(f"  [alpha = {int(alpha*100):2d}%] -> Extract: {ext_ms:7.1f} ms | R²: {m_a['R2']:.4f} | CV-R²: {m_a['CV_R2']:.4f} | MAE: {m_a['MAE']:.2f} ms")
    pd.DataFrame(sensitivity_rows).to_csv("results/sampling_sensitivity.csv", index=False)

    print("\n[*] Feature Importance Analysis:")
    for feat, imp in sorted(best_predictor.feature_importances_.items(), key=lambda x: x[1], reverse=True):
        bar = "#" * int(imp * 40)
        print(f"  - {feat:22s} : {imp:.4f} {bar}")

    # Save model
    best_predictor.save(output_model_path)
    print(f"[+] Saved trained model to {output_model_path}")

    # Save extracted dataset with predictions
    df_dataset["predicted_workload_ms"] = best_predictor.predict(df_dataset)
    results_dataset_path = "results/workload_predictions.csv"
    df_dataset.to_csv(results_dataset_path, index=False)
    print(f"[+] Saved workload predictions dataset to {results_dataset_path}")

    return best_predictor, df_dataset


if __name__ == "__main__":
    run_training_pipeline()
