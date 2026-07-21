#!/usr/bin/env python3
"""
Improved rerun: Retry failed cases with persistence tracking.
Skip cases that fail N times to avoid infinite loops.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from component_ablation_common import write_jsonl
from rerun_failed_ablation_cases import (
    load_jsonl,
    rerun_record,
    select_rows,
)


def rerun_with_persistence_skip(
    run_dir: Path,
    rows_to_rerun: List[Dict[str, Any]],
    meta: Dict[str, Any],
    args: argparse.Namespace,
    original_rows: List[Dict[str, Any]],
    out_file: Path,
    skip_after_failures: int = 2,
) -> tuple[List[Dict[str, Any]], List[str]]:
    """
    Rerun rows, but skip any that fail `skip_after_failures` times.
    """
    rerun_results = []
    skipped_cases = []
    failure_counts = {}  # (case_id, arm) -> failure_count
    merged_dict = {(r["case_id"], r["arm"]): r for r in original_rows}

    print(f"\nRerunning {len(rows_to_rerun)} records (skip persistent failures after {skip_after_failures} attempts)...\n")

    for idx, row in enumerate(rows_to_rerun, 1):
        case_id = str(row["case_id"])
        arm = str(row["arm"])
        key = (case_id, arm)

        # Check if this case has already failed too many times
        if failure_counts.get(key, 0) >= skip_after_failures:
            print(f"[{idx}/{len(rows_to_rerun)}] {case_id} {arm} | SKIPPED (persistent failures)")
            skipped_cases.append(case_id)
            rerun_results.append(row)  # Keep original
            merged_dict[key] = row
            # Persist checkpoint after every processed record.
            write_jsonl(out_file, list(merged_dict.values()))
            continue

        # Try to rerun
        result = rerun_record(row, meta, args)
        judge_status = result.get("judge_status", "unknown")

        if judge_status == "error":
            failure_counts[key] = failure_counts.get(key, 0) + 1
            attempt_num = failure_counts[key]
            print(f"[{idx}/{len(rows_to_rerun)}] {case_id} {arm} | FAILED (attempt {attempt_num}/{skip_after_failures})")
        else:
            print(f"[{idx}/{len(rows_to_rerun)}] {case_id} {arm} | {judge_status.upper()}")

        rerun_results.append(result)
        merged_dict[key] = result
        # Persist checkpoint after every processed record.
        write_jsonl(out_file, list(merged_dict.values()))

    return list(merged_dict.values()), skipped_cases


def main():
    parser = argparse.ArgumentParser(description="Rerun failed records with persistence skipping")
    parser.add_argument("--run-dir", required=True, help="Path to outputs/ablation/<run_id>")
    parser.add_argument(
        "--status-filter",
        choices=["error", "skipped", "non-success"],
        default="non-success",
    )
    parser.add_argument("--llama-timeout-sec", type=int, default=180)
    parser.add_argument("--llama-retries", type=int, default=2)
    parser.add_argument("--judge-ollama-timeout-sec", type=int, default=120)
    parser.add_argument("--judge-ollama-retries", type=int, default=1)
    parser.add_argument("--medgemma-timeout-sec", type=int, default=120)
    parser.add_argument("--medgemma-retries", type=int, default=1)
    parser.add_argument("--skip-after-failures", type=int, default=2, help="Skip if fails N times")
    parser.add_argument("--out-suffix", default="retryfix")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    per_case = run_dir / "per_case.jsonl"

    if not per_case.exists():
        print(f"❌ Not found: {per_case}")
        sys.exit(1)

    # Load original
    rows = load_jsonl(per_case)
    rows_to_rerun = select_rows(rows, args.status_filter)
    print(f"Selected {len(rows_to_rerun)} records for rerun (mode={args.status_filter})")

    # Load metadata
    meta_path = run_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    # Output path used as an on-disk checkpoint after each record.
    out_file = run_dir / f"per_case_{args.out_suffix}.jsonl"
    # Initialize checkpoint file with the original rows.
    write_jsonl(out_file, rows)
    print(f"Initialized checkpoint file: {out_file}")

    # Rerun with persistence logic
    merged_rows, skipped_cases = rerun_with_persistence_skip(
        run_dir,
        rows_to_rerun,
        meta,
        args,
        original_rows=rows,
        out_file=out_file,
        skip_after_failures=args.skip_after_failures,
    )

    if skipped_cases:
        print(f"\n⚠️  Skipped {len(skipped_cases)} cases due to persistent failures:")
        for case_id in skipped_cases[:10]:
            print(f"  - {case_id}")
        if len(skipped_cases) > 10:
            print(f"  ... and {len(skipped_cases) - 10} more")

    # Write final merged results (also already checkpointed incrementally).
    write_jsonl(out_file, merged_rows)
    print(f"\n✅ Merged results written to {out_file}")

    # Report
    success_count = sum(1 for r in merged_rows if r.get("judge_status") == "success")
    error_count = sum(1 for r in merged_rows if r.get("judge_status") == "error")
    skipped_count = sum(1 for r in merged_rows if r.get("judge_status") == "skipped")

    print(f"\n📊 Results: {success_count} success, {error_count} error, {skipped_count} skipped (total: {len(merged_rows)})")


if __name__ == "__main__":
    main()
