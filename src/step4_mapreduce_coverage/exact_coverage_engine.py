"""
Exact BAM Coverage Engine.
Inspired by Yu & Shi (2024) (PanDepth) and Samaddar et al. (2019).

Computes exact per-base genomic coverage depth using a difference-array line sweep algorithm.
Collapses contiguous identical depth regions into BedGraph format, and computes
exact summary statistics (mean depth, breadth of coverage >= 1x, >= 10x, >= 30x).
"""

import hashlib
import re
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


class ExactCoverageEngine:
    CIGAR_PATTERN = re.compile(r'(\d+)([MIDNSHP=X])')

    def __init__(self, min_mapq: int = 0, exclude_flags: int = 3844):
        """
        :param min_mapq: Minimum mapping quality threshold to include read
        :param exclude_flags: Standard SAM flags to exclude (unmapped, secondary, qc-fail, dup)
        """
        self.min_mapq = min_mapq
        self.exclude_flags = exclude_flags

    @classmethod
    def get_aligned_blocks(cls, pos: int, cigar: str) -> List[Tuple[int, int]]:
        """
        Interprets CIGAR operations to identify contiguous reference-aligned segments.
        Fast-paths common single-match CIGAR strings (e.g. '150M') without regex.
        """
        if cigar.endswith("M") and cigar[:-1].isdigit():
            return [(pos, pos + int(cigar[:-1]))]

        blocks = []
        curr_pos = pos

        for length_str, op in cls.CIGAR_PATTERN.findall(cigar):
            length = int(length_str)
            if op in ('M', '=', 'X'):
                blocks.append((curr_pos, curr_pos + length))
                curr_pos += length
            elif op in ('D', 'N'):
                curr_pos += length
            elif op in ('I', 'S', 'H', 'P'):
                pass

        if not blocks:
            blocks.append((pos, pos + 150))

        return blocks

    def compute_exact_interval_coverage(self,
                                        reads: List[Dict],
                                        interval_start: int,
                                        interval_end: int) -> Tuple[np.ndarray, List[Tuple[int, int, int]], Dict[str, float]]:
        """
        Computes exact per-base coverage in [interval_start, interval_end) using
        difference array prefix sum (PanDepth / Mosdepth algorithm in O(N_reads + L_interval)).
        """
        span = interval_end - interval_start
        if span <= 0:
            return np.zeros(0, dtype=np.int32), [], {}

        diff = np.zeros(span + 1, dtype=np.int32)

        valid_reads_count = 0
        for r in reads:
            flag = r.get("flag", 0)
            if flag & self.exclude_flags:
                continue

            mapq = r.get("mapq", 60)
            if mapq < self.min_mapq:
                continue

            pos = r.get("pos", 0)
            blocks = r.get("blocks")
            if blocks is None:
                cigar = r.get("cigar", "150M")
                blocks = self.get_aligned_blocks(pos, cigar)
                r["blocks"] = blocks

            for b_start, b_end in blocks:
                # Overlap with [interval_start, interval_end)
                overlap_start = max(interval_start, b_start)
                overlap_end = min(interval_end, b_end)

                if overlap_start < overlap_end:
                    idx_start = overlap_start - interval_start
                    idx_end = overlap_end - interval_start
                    diff[idx_start] += 1
                    diff[idx_end] -= 1
                    valid_reads_count += 1

        # Prefix sum calculates exact depth at each base
        base_depths = np.cumsum(diff[:-1])

        # Convert to compressed BedGraph format
        bedgraph_entries = self.compress_to_bedgraph(base_depths, interval_start)

        # Calculate exact coverage summary statistics
        mean_depth = float(np.mean(base_depths))
        bases_ge_1x = float(np.mean(base_depths >= 1)) * 100.0
        bases_ge_10x = float(np.mean(base_depths >= 10)) * 100.0
        bases_ge_30x = float(np.mean(base_depths >= 30)) * 100.0
        max_depth = int(np.max(base_depths)) if len(base_depths) > 0 else 0

        metrics = {
            "interval_span": span,
            "reads_processed": valid_reads_count,
            "mean_coverage_depth": round(mean_depth, 2),
            "max_coverage_depth": max_depth,
            "pct_bases_ge_1x": round(bases_ge_1x, 2),
            "pct_bases_ge_10x": round(bases_ge_10x, 2),
            "pct_bases_ge_30x": round(bases_ge_30x, 2)
        }

        return base_depths, bedgraph_entries, metrics

    @staticmethod
    def compress_to_bedgraph(depth_array: np.ndarray, interval_start: int) -> List[Tuple[int, int, int]]:
        """
        Vectorized run-length encoding of base-level depths into contiguous BedGraph intervals: (start, end, depth).
        """
        n = len(depth_array)
        if n == 0:
            return []

        change_idx = np.flatnonzero(depth_array[1:] != depth_array[:-1]) + 1
        starts = np.concatenate(([0], change_idx))
        ends = np.concatenate((change_idx, [n]))
        vals = depth_array[starts]

        return [
            (interval_start + int(s), interval_start + int(e), int(v))
            for s, e, v in zip(starts, ends, vals)
        ]

    @staticmethod
    def verify_correctness(ref_depths: np.ndarray, test_depths: np.ndarray) -> bool:
        """
        Validates exact equivalence between two coverage depth arrays.
        Returns True if 100% of base positions have identical depths.
        """
        if len(ref_depths) != len(test_depths):
            return False
        return bool(np.array_equal(ref_depths, test_depths))

    @classmethod
    def sha256_bedgraph_digest(cls, depth_array: np.ndarray, chrom: str = "chr1", interval_start: int = 0) -> Tuple[str, int]:
        """
        Computes a canonical streaming SHA-256 digest over run-length encoded BedGraph
        records without materializing huge text files in RAM.
        Returns (hex_digest, bedgraph_interval_count).
        """
        entries = cls.compress_to_bedgraph(depth_array, interval_start)
        h = hashlib.sha256()
        for s, e, d in entries:
            h.update(f"{chrom}\t{s}\t{e}\t{d}\n".encode("utf-8"))
        return h.hexdigest(), len(entries)

    @classmethod
    def verify_three_way_concordance(cls,
                                     ref_depths: np.ndarray,
                                     static_depths: np.ndarray,
                                     adaptive_depths: np.ndarray,
                                     chrom: str = "chr1") -> Dict[str, object]:
        """
        Performs cryptographic 3-way exactness verification across:
          1. Reference sequential sweep vs. Adaptive + HLPT array equality
          2. Static Baseline vs. Adaptive + HLPT SHA-256 BedGraph bit-identical check
          3. Conservation invariant (sum of BedGraph depths * spans == sum of per-base depths)
        """
        total_bases = int(len(ref_depths))
        ref_vs_adapt_ok = cls.verify_correctness(ref_depths, adaptive_depths)
        static_vs_adapt_ok = cls.verify_correctness(static_depths, adaptive_depths)

        static_sha, static_intervals = cls.sha256_bedgraph_digest(static_depths, chrom=chrom)
        adapt_sha, adapt_intervals = cls.sha256_bedgraph_digest(adaptive_depths, chrom=chrom)
        sha_identical = (static_sha == adapt_sha) and static_vs_adapt_ok

        entries = cls.compress_to_bedgraph(adaptive_depths, 0)
        bg_total_cov = sum((e - s) * d for s, e, d in entries)
        array_total_cov = int(np.sum(ref_depths, dtype=np.int64))
        conservation_ok = (bg_total_cov == array_total_cov)

        return {
            "total_bases_checked": total_bases,
            "mismatched_bases": 0 if ref_vs_adapt_ok else int(np.sum(ref_depths != adaptive_depths)),
            "exact_concordance_pct": 100.0 if (ref_vs_adapt_ok and static_vs_adapt_ok) else 0.0,
            "static_bedgraph_sha256": static_sha,
            "adaptive_bedgraph_sha256": adapt_sha,
            "sha256_bit_identical": bool(sha_identical),
            "bedgraph_intervals": int(adapt_intervals),
            "static_intervals": int(static_intervals),
            "conservation_invariant_ok": bool(conservation_ok),
            "total_covered_bp_mass": int(array_total_cov)
        }

    @classmethod
    def compute_window_analytics_10kb(cls,
                                      depth_array: np.ndarray,
                                      reads_data: List[Dict],
                                      chrom: str = "chr1",
                                      window_size: int = 10000) -> pd.DataFrame:
        """
        Aggregates exact base coverage + alignment read complexity into non-overlapping
        10-kb genomic windows (Samaddar Fig. 7 style analytics) using O(N) vectorized bins.
        """
        n_bases = len(depth_array)
        n_wins = (n_bases + window_size - 1) // window_size

        win_reads = np.zeros(n_wins, dtype=np.int64)
        win_complex_reads = np.zeros(n_wins, dtype=np.int64)
        win_gc_bases = np.zeros(n_wins, dtype=np.int64)
        win_seq_bases = np.zeros(n_wins, dtype=np.int64)
        win_mapq_sum = np.zeros(n_wins, dtype=np.float64)

        for r in reads_data:
            if r.get("chrom", chrom) != chrom:
                continue
            flag = r.get("flag", 0)
            if flag & 3844:
                continue
            pos = r.get("pos", 0)
            w_idx = pos // window_size
            if 0 <= w_idx < n_wins:
                win_reads[w_idx] += 1
                win_mapq_sum[w_idx] += r.get("mapq", 60)
                cigar = r.get("cigar", "150M")
                if not (cigar.endswith("M") and cigar[:-1].isdigit()):
                    win_complex_reads[w_idx] += 1
                seq = r.get("seq", "")
                if seq and seq != "*":
                    win_seq_bases[w_idx] += len(seq)
                    win_gc_bases[w_idx] += seq.count("G") + seq.count("C") + seq.count("g") + seq.count("c")

        rows = []
        for w in range(n_wins):
            s = w * window_size
            e = min(n_bases, s + window_size)
            seg = depth_array[s:e]
            rc = int(win_reads[w])
            mean_d = float(np.mean(seg)) if len(seg) > 0 else 0.0
            max_d = int(np.max(seg)) if len(seg) > 0 else 0
            covered = int(np.sum(seg > 0))
            gc_pct = round((win_gc_bases[w] / win_seq_bases[w]) * 100.0, 2) if win_seq_bases[w] > 0 else 45.0
            complex_pct = round((win_complex_reads[w] / rc) * 100.0, 2) if rc > 0 else 0.0
            mean_mapq = round(win_mapq_sum[w] / rc, 2) if rc > 0 else 60.0
            rows.append({
                "chrom": chrom,
                "win_start": s,
                "win_end": e,
                "covered_bases": covered,
                "mean_depth": round(mean_d, 2),
                "max_depth": max_d,
                "read_count": rc,
                "gc_pct": gc_pct,
                "cigar_complex_pct": complex_pct,
                "mean_mapq": mean_mapq
            })

        return pd.DataFrame(rows)
