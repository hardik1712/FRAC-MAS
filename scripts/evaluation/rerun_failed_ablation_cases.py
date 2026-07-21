#!/usr/bin/env python3
"""
Rerun only failed/non-success records from an existing ablation run.

This script reads an existing per_case.jsonl, retries selected records,
merges updated rows back into a patched run directory, and re-runs analysis.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from component_ablation_common import CaseResult, dataclass_to_dict, validate_judge_result, write_json, write_jsonl
from llm_component_judge import score_case
from run_component_ablation import (
    aggregate_two_judges,
    build_judge_payload,
    resolve_path,
    run_full_system_component,
    run_gemini_vision_component,
    run_llama_vision_component,
    run_medgemma_component,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rerun failed/non-success ablation records")
    parser.add_argument("--run-dir", required=True, help="Path to outputs/ablation/<run_id>")
    parser.add_argument(
        "--status-filter",
        choices=["error", "skipped", "non-success"],
        default="non-success",
        help="Which records to rerun",
    )
    parser.add_argument("--llama-timeout-sec", type=int, default=180)
    parser.add_argument("--llama-retries", type=int, default=2)
    parser.add_argument("--judge-ollama-timeout-sec", type=int, default=120)
    parser.add_argument("--judge-ollama-retries", type=int, default=1)
    parser.add_argument("--medgemma-timeout-sec", type=int, default=120)
    parser.add_argument("--medgemma-retries", type=int, default=1)
    parser.add_argument("--out-suffix", default="retryfix")
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def select_rows(rows: List[Dict[str, Any]], mode: str) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    for r in rows:
        js = str(r.get("judge_status", ""))
        if mode == "error" and js == "error":
            selected.append(r)
        elif mode == "skipped" and js == "skipped":
            selected.append(r)
        elif mode == "non-success" and js != "success":
            selected.append(r)
    return selected


def rerun_record(record: Dict[str, Any], meta: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    arm = str(record["arm"])
    start = time.time()
    component_output: Dict[str, Any] = {}
    component_status = "success"
    judge_status = "success"
    err = ""

    try:
        image = Image.open(resolve_path(str(record["image_path"]))).convert("RGB")
        predicted_label = str(record["predicted_label"])
        predicted_conf = float(record["predicted_confidence"])

        if arm == "full_system":
            component_output = run_full_system_component(
                image=image,
                prediction=predicted_label,
                confidence=predicted_conf,
                llama_model=str(meta.get("llama_model", "llama3.2-vision:latest")),
                medgemma_mode=str(meta.get("medgemma_mode", "hf_spaces")),
                medgemma_timeout_sec=args.medgemma_timeout_sec,
                medgemma_retries=args.medgemma_retries,
                show_dependency_output=False,
            )
        elif arm == "medgemma":
            component_output = run_medgemma_component(
                image=image,
                prediction=predicted_label,
                confidence=predicted_conf,
                mode=str(meta.get("medgemma_mode", "hf_spaces")),
                timeout_sec=args.medgemma_timeout_sec,
                max_retries=args.medgemma_retries,
                show_dependency_output=False,
            )
        elif arm == "gemini_vision":
            component_output = run_gemini_vision_component(image, predicted_label, predicted_conf)
        elif arm == "llama_vision":
            component_output = run_llama_vision_component(
                image=image,
                prediction=predicted_label,
                confidence=predicted_conf,
                model_name=str(meta.get("llama_model", "llama3.2-vision:latest")),
                timeout_sec=args.llama_timeout_sec,
                max_retries=args.llama_retries,
            )
        else:
            raise ValueError(f"Unsupported arm: {arm}")

        judge_payload = build_judge_payload(
            arm=arm,
            case_id=str(record["case_id"]),
            true_label=str(record["true_label"]),
            predicted_label=predicted_label,
            predicted_confidence=predicted_conf,
            component_output=component_output,
            blind_mode=str(meta.get("judge_blind_mode", "redact")),
            payload_mode=str(meta.get("judge_payload_mode", "compact")),
            max_text_chars=int(meta.get("judge_max_text_chars", 220)),
        )
        judge_raw = score_case(
            case_payload=judge_payload,
            provider=str(meta.get("judge_provider", "ollama")),
            model_name=str(meta.get("judge_model", "phi4-mini:3.8b")),
            ollama_timeout_sec=args.judge_ollama_timeout_sec,
            ollama_retries=args.judge_ollama_retries,
        )

        secondary_provider = str(meta.get("secondary_judge_provider", "") or "")
        secondary_model = str(meta.get("secondary_judge_model", "") or "")
        if secondary_provider:
            judge_raw_2 = score_case(
                case_payload=judge_payload,
                provider=secondary_provider,
                model_name=secondary_model,
                ollama_timeout_sec=args.judge_ollama_timeout_sec,
                ollama_retries=args.judge_ollama_retries,
            )
            judge_raw = aggregate_two_judges(judge_raw, judge_raw_2, str(meta.get("judge_aggregation", "median")))

        judge = validate_judge_result(judge_raw)
    except Exception as exc:
        err = str(exc)
        component_status = "success" if component_output else "error"
        judge_status = "error"
        judge = validate_judge_result(
            {
                "technical_accuracy_likert": 1,
                "patient_readability_likert": 1,
                "factor_explanations": {
                    "technical": f"Evaluation error: {err}",
                    "medical": f"Evaluation error: {err}",
                    "correctness": f"Evaluation error: {err}",
                    "patient_readability": f"Evaluation error: {err}",
                },
            }
        )

    updated = CaseResult(
        run_id=str(record["run_id"]),
        arm=arm,
        case_id=str(record["case_id"]),
        image_path=str(record["image_path"]),
        true_label=str(record["true_label"]),
        predicted_label=str(record["predicted_label"]),
        predicted_confidence=float(record["predicted_confidence"]),
        component_output=component_output,
        judge=judge,
        latency_ms=(time.time() - start) * 1000.0,
        error=err,
        component_status=component_status,
        judge_status=judge_status,
    )
    return dataclass_to_dict(updated)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)

    per_case_path = run_dir / "per_case.jsonl"
    meta_path = run_dir / "run_meta.json"
    if not per_case_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Missing per_case.jsonl or run_meta.json in run-dir")

    rows = load_jsonl(per_case_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    selected = select_rows(rows, args.status_filter)
    print(f"Selected {len(selected)} records for rerun (mode={args.status_filter})")
    if not selected:
        return

    rerun_rows: List[Dict[str, Any]] = []
    for i, rec in enumerate(selected, start=1):
        updated = rerun_record(rec, meta, args)
        rerun_rows.append(updated)
        print(
            f"[{i}/{len(selected)}] {updated['case_id']} {updated['arm']} | "
            f"judge_status={updated['judge_status']} | error={(updated.get('error') or '')[:100]}"
        )

    ts = int(time.time())
    patched_dir = run_dir.parent / f"{run_dir.name}_{args.out_suffix}_{ts}"
    patched_dir.mkdir(parents=True, exist_ok=True)

    by_key = {(r["case_id"], r["arm"]): r for r in rerun_rows}
    merged_rows: List[Dict[str, Any]] = []
    for r in rows:
        merged_rows.append(by_key.get((r["case_id"], r["arm"]), r))

    write_jsonl(patched_dir / "per_case.jsonl", merged_rows)
    write_json(patched_dir / "per_case.json", {"run_id": patched_dir.name, "rows": merged_rows})

    patched_meta = dict(meta)
    patched_meta["run_id"] = patched_dir.name
    patched_meta["parent_run_id"] = run_dir.name
    patched_meta["retry_source_status_filter"] = args.status_filter
    patched_meta["retry_records"] = len(selected)
    patched_meta["retry_overrides"] = {
        "llama_timeout_sec": args.llama_timeout_sec,
        "llama_retries": args.llama_retries,
        "judge_ollama_timeout_sec": args.judge_ollama_timeout_sec,
        "judge_ollama_retries": args.judge_ollama_retries,
        "medgemma_timeout_sec": args.medgemma_timeout_sec,
        "medgemma_retries": args.medgemma_retries,
    }
    write_json(patched_dir / "run_meta.json", patched_meta)
    write_jsonl(patched_dir / "rerun_only.jsonl", rerun_rows)

    analyze_script = THIS_DIR / "analyze_component_ablation.py"
    subprocess.run([sys.executable, str(analyze_script), "--run-dir", str(patched_dir)], check=False)

    print(f"Patched run written to: {patched_dir}")
    print(f"Rerun-only rows: {patched_dir / 'rerun_only.jsonl'}")


if __name__ == "__main__":
    main()
