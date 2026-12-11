"""
Columnar Snappy Parquet & Compressed BedGraph Repository Builder.
Adapts streaming Snappy-compressed columnar Parquet archival (Samaddar repo pattern)
for exact BedGraph coverage and 10-kb genomic window analytics.
"""

import gzip
import json
import os
from typing import Dict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .exact_coverage_engine import ExactCoverageEngine


def export_coverage_repository(depth_array: np.ndarray,
                               df_windows_10kb: pd.DataFrame,
                               chrom: str = "chr1",
                               out_dir: str = "results") -> Dict[str, object]:
    """
    Exports verified exact coverage into:
      1. coverage_exact.bedgraph      (Raw RLE BedGraph TSV)
      2. coverage_exact.bedgraph.gz   (GZIP-compressed BedGraph)
      3. coverage_exact.parquet       (Columnar Snappy-compressed Apache Parquet)
      4. window_analytics_10kb.tsv    (10-kb genomic window summary table)
      5. storage_compression.json     (Exact byte sizes & compression ratios)
    """
    os.makedirs(out_dir, exist_ok=True)
    entries = ExactCoverageEngine.compress_to_bedgraph(depth_array, 0)

    raw_path = os.path.join(out_dir, "coverage_exact.bedgraph")
    gz_path = os.path.join(out_dir, "coverage_exact.bedgraph.gz")
    pq_path = os.path.join(out_dir, "coverage_exact.parquet")
    win_tsv_path = os.path.join(out_dir, "window_analytics_10kb.tsv")
    win_pq_path = os.path.join(out_dir, "window_analytics_10kb.parquet")

    # 1. Write Raw BedGraph + GZIP BedGraph in one pass
    lines = [f"{chrom}\t{s}\t{e}\t{d}\n" for s, e, d in entries]
    raw_bytes = "".join(lines).encode("utf-8")
    with open(raw_path, "wb") as f_raw:
        f_raw.write(raw_bytes)
    with gzip.open(gz_path, "wb", compresslevel=6) as f_gz:
        f_gz.write(raw_bytes)

    # 2. Write Columnar Apache Parquet with Snappy compression
    starts = np.fromiter((e[0] for e in entries), dtype=np.int64, count=len(entries))
    ends = np.fromiter((e[1] for e in entries), dtype=np.int64, count=len(entries))
    depths = np.fromiter((e[2] for e in entries), dtype=np.int32, count=len(entries))
    spans = (ends - starts).astype(np.int32)

    schema = pa.schema([
        ("chrom", pa.string()),
        ("start", pa.int64()),
        ("end", pa.int64()),
        ("span", pa.int32()),
        ("depth", pa.int32()),
    ])
    table = pa.table({
        "chrom": pa.array([chrom] * len(entries), type=pa.string()),
        "start": pa.array(starts, type=pa.int64()),
        "end": pa.array(ends, type=pa.int64()),
        "span": pa.array(spans, type=pa.int32()),
        "depth": pa.array(depths, type=pa.int32()),
    }, schema=schema)
    pq.write_table(table, pq_path, compression="snappy")

    # 3. Export 10-kb window analytics (TSV + Snappy Parquet)
    df_windows_10kb.to_csv(win_tsv_path, sep="\t", index=False)
    pq.write_table(pa.Table.from_pandas(df_windows_10kb, preserve_index=False), win_pq_path, compression="snappy")

    raw_sz = os.path.getsize(raw_path)
    gz_sz = os.path.getsize(gz_path)
    pq_sz = os.path.getsize(pq_path)
    dense_equiv_bytes = len(depth_array) * 24  # Equivalent per-base 18-col/dense TSV estimate

    storage_info = {
        "bedgraph_intervals": len(entries),
        "raw_bedgraph_bytes": raw_sz,
        "gzip_bedgraph_bytes": gz_sz,
        "parquet_snappy_bytes": pq_sz,
        "raw_bedgraph_mb": round(raw_sz / (1024 * 1024), 3),
        "gzip_bedgraph_mb": round(gz_sz / (1024 * 1024), 3),
        "parquet_snappy_mb": round(pq_sz / (1024 * 1024), 3),
        "parquet_vs_raw_ratio": round(raw_sz / pq_sz, 2) if pq_sz > 0 else 0.0,
        "gzip_vs_raw_ratio": round(raw_sz / gz_sz, 2) if gz_sz > 0 else 0.0,
        "rle_parquet_vs_perbase_ratio": round(dense_equiv_bytes / pq_sz, 2) if pq_sz > 0 else 0.0,
        "window_count_10kb": int(len(df_windows_10kb)),
        "parquet_file": "results/coverage_exact.parquet",
        "gzip_file": "results/coverage_exact.bedgraph.gz",
        "windows_tsv": "results/window_analytics_10kb.tsv"
    }

    with open(os.path.join(out_dir, "storage_compression.json"), "w", encoding="utf-8") as f:
        json.dump(storage_info, f, indent=2)

    return storage_info
