"""
Real Multi-Process Parallel MapReduce Executor (Windows/Linux Cross-Platform).
Executes genuine parallel Map (with true per-worker InputSplits) -> Shuffle/Sort -> Reduce
workers across genomic partitions (Static Fixed vs. Adaptive Balanced) using OS worker processes,
measuring real wall-clock execution speed, worker straggler variance, and SHA-256 identity.
"""

import bisect
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np

from .exact_coverage_engine import ExactCoverageEngine


def _map_worker_split(args: Tuple[List[Tuple[int, int]], List[Tuple[int, str]]]) -> Tuple[float, List[Tuple[int, int, int]]]:
    """
    Worker OS process executing the Map + local difference-array Combine step
    over its assigned partition InputSplits.
    """
    tasks_batch, split_reads = args
    t0 = time.perf_counter()
    engine = ExactCoverageEngine(min_mapq=0, exclude_flags=3844)
    positions = [r[0] for r in split_reads]

    all_entries: List[Tuple[int, int, int]] = []
    for start, end in tasks_batch:
        i0 = bisect.bisect_left(positions, max(0, start - 300))
        i1 = bisect.bisect_right(positions, end)
        span = end - start
        if span <= 0:
            continue
        diff = np.zeros(span + 1, dtype=np.int32)
        for idx in range(i0, i1):
            pos, cigar = split_reads[idx]
            for bs, be in engine.get_aligned_blocks(pos, cigar):
                os_ = start if start > bs else bs
                oe_ = end if end < be else be
                if os_ < oe_:
                    diff[os_ - start] += 1
                    diff[oe_ - start] -= 1
        depths = np.cumsum(diff[:-1])
        all_entries.extend(ExactCoverageEngine.compress_to_bedgraph(depths, start))

    return (time.perf_counter() - t0) * 1000.0, all_entries


def _reduce_merge_bedgraph(entries_lists: List[List[Tuple[int, int, int]]], chrom: str = "chr1") -> Tuple[str, int]:
    """
    Hadoop Reduce step: sorts shuffled Map slices by genomic start coordinate and
    merges contiguous identical-depth segments into canonical BedGraph SHA-256 digest.
    """
    flat: List[Tuple[int, int, int]] = []
    for sub in entries_lists:
        flat.extend(sub)
    flat.sort(key=lambda x: x[0])

    h = hashlib.sha256()
    merged_count = 0
    cur_s = cur_e = cur_d = None
    for s, e, d in flat:
        if cur_s is not None and cur_e == s and cur_d == d:
            cur_e = e
        else:
            if cur_s is not None:
                h.update(f"{chrom}\t{cur_s}\t{cur_e}\t{cur_d}\n".encode("utf-8"))
                merged_count += 1
            cur_s, cur_e, cur_d = s, e, d
    if cur_s is not None:
        h.update(f"{chrom}\t{cur_s}\t{cur_e}\t{cur_d}\n".encode("utf-8"))
        merged_count += 1
    return h.hexdigest(), merged_count


def run_parallel_mapreduce_ab(reads_data: List[Dict],
                              static_tasks: List[Dict],
                              adaptive_tasks: List[Dict],
                              chrom: str = "chr1",
                              num_workers: int = 4) -> Dict[str, object]:
    """
    Runs real multi-process Map -> Shuffle -> Reduce benchmarks on the host CPU cores:
      - Static MapReduce: assigns fixed 100 kbp partitions in default HDFS block order (modulo).
      - Adaptive MapReduce: splits hotspots via ML predictions and dispatches sorted LPT queues.
    Returns genuine wall-clock timings, per-worker OS process durations, and SHA-256 parity.
    """
    lightweight_reads = [
        (int(r["pos"]), str(r.get("cigar", "150M")))
        for r in reads_data
        if (r.get("flag", 0) & 3844) == 0
    ]
    lightweight_reads.sort(key=lambda x: x[0])
    positions = [r[0] for r in lightweight_reads]

    def _run_mode(task_list: List[Dict], balance_by_pred: bool) -> Dict[str, object]:
        worker_queues: List[List[Tuple[int, int]]] = [[] for _ in range(num_workers)]
        worker_est_loads = [0.0] * num_workers

        ordered = (
            sorted(task_list, key=lambda x: float(x.get("predicted_workload_ms", 1.0)), reverse=True)
            if balance_by_pred else list(task_list)
        )

        for idx, t in enumerate(ordered):
            if balance_by_pred:
                w_idx = min(range(num_workers), key=lambda w: worker_est_loads[w])
                worker_est_loads[w_idx] += float(t.get("predicted_workload_ms", 1.0))
            else:
                w_idx = idx % num_workers
            worker_queues[w_idx].append((int(t["start"]), int(t["end"])))

        # Build minimal, strictly non-duplicate per-worker InputSplits
        batches = []
        for wq in worker_queues:
            if not wq:
                continue
            wq_sorted = sorted(wq, key=lambda x: x[0])
            # Merge overlapping [s-300, e) windows before slicing so boundary reads are never duplicated
            merged_windows: List[List[int]] = []
            for s, e in wq_sorted:
                rs = max(0, s - 300)
                if merged_windows and rs <= merged_windows[-1][1]:
                    if e > merged_windows[-1][1]:
                        merged_windows[-1][1] = e
                else:
                    merged_windows.append([rs, e])

            worker_reads: List[Tuple[int, str]] = []
            for rs, re_ in merged_windows:
                i0 = bisect.bisect_left(positions, rs)
                i1 = bisect.bisect_right(positions, re_)
                worker_reads.extend(lightweight_reads[i0:i1])
            batches.append((wq_sorted, worker_reads))

        t_map_start = time.perf_counter()
        worker_ms = []
        map_outputs = []
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            for w_elapsed_ms, entries in pool.map(_map_worker_split, batches):
                worker_ms.append(round(w_elapsed_ms, 2))
                map_outputs.append(entries)
        map_wall_ms = (time.perf_counter() - t_map_start) * 1000.0

        t_red_start = time.perf_counter()
        sha_hex, interval_cnt = _reduce_merge_bedgraph(map_outputs, chrom=chrom)
        red_wall_ms = (time.perf_counter() - t_red_start) * 1000.0

        return {
            "wall_total_s": round((map_wall_ms + red_wall_ms) / 1000.0, 3),
            "map_wall_s": round(map_wall_ms / 1000.0, 3),
            "reduce_wall_s": round(red_wall_ms / 1000.0, 3),
            "worker_durations_ms": worker_ms,
            "worker_straggler_ms": round(max(worker_ms) - min(worker_ms), 2) if worker_ms else 0.0,
            "bedgraph_sha256": sha_hex,
            "merged_intervals": interval_cnt
        }

    st_res = _run_mode(static_tasks, balance_by_pred=False)
    ad_res = _run_mode(adaptive_tasks, balance_by_pred=True)

    speedup = round(st_res["wall_total_s"] / max(0.001, ad_res["wall_total_s"]), 3)
    straggler_drop = round(
        ((st_res["worker_straggler_ms"] - ad_res["worker_straggler_ms"]) / max(0.01, st_res["worker_straggler_ms"])) * 100.0,
        2
    )
    sha_match = (st_res["bedgraph_sha256"] == ad_res["bedgraph_sha256"])

    return {
        "workers_count": num_workers,
        "static_mr": st_res,
        "adaptive_mr": ad_res,
        "real_mr_speedup_x": speedup,
        "real_mr_straggler_drop_pct": straggler_drop,
        "mr_sha256_bit_identical": sha_match
    }
