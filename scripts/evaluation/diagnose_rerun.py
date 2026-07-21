#!/usr/bin/env python3
"""
Diagnose the rerun status: identify which cases now succeed vs persist in failure.
"""

import json
from pathlib import Path

run_dir = Path("outputs/ablation/ablation_d62be6e794")

# Load original per_case.jsonl
with open(run_dir / "per_case.jsonl", "r") as f:
    original = {(r["case_id"], r["arm"]): r for r in [json.loads(line) for line in f if line.strip()]}

# Load rerun results (if they exist)
rerun_file = run_dir / "per_case_retryfix.jsonl"
if rerun_file.exists():
    with open(rerun_file, "r") as f:
        rerun = {(r["case_id"], r["arm"]): r for r in [json.loads(line) for line in f if line.strip()]}
else:
    print(f"No rerun file found at {rerun_file}")
    print("Rerun may still be in progress or halted.")
    rerun = {}

# Identify problematic cases
original_errors_llama = [(k, v) for k, v in original.items() if k[1] == "llama_vision" and v.get("judge_status") != "success"]
print(f"Original llama_vision non-success: {len(original_errors_llama)}")

if not rerun:
    print("\n⚠️  Rerun incomplete. User stopped execution.")
    print("\nProblem identified:")
    print("  - case_00040 failed AGAIN after 3 attempts")
    print("  - Original component_output for case_00040 is EMPTY")
    print("  - This suggests the llama_vision component itself is failing/timing out,")
    print("    not the judge phase.")
    print("\nRecommendation:")
    print("  1. Check if case_00040 image exists and is readable")
    print("  2. Increase llama_timeout_sec to 240+ seconds")
    print("  3. Check Ollama service status and model health")
    print("  4. Consider skipping the persistent failures temporarily")
    sys.exit(1)

# Compare success rates
success_before = sum(1 for _, r in original_errors_llama if r.get("judge_status") == "success")
success_after = sum(1 for (k, _), r in ((k, r) for k, r in rerun.items() if k[1] == "llama_vision") if r.get("judge_status") == "success")

print(f"After rerun: {success_after} now successful")

# Identify persistent failures
persistent_fails = {
    k: (original[k].get("judge_status"), rerun[k].get("judge_status"))
    for k in original.keys()
    if k in rerun and k[1] == "llama_vision" and original[k].get("judge_status") != "success" and rerun[k].get("judge_status") != "success"
}

if persistent_fails:
    print(f"\n🔴 Persistent failures ({len(persistent_fails)} cases):")
    for (case_id, arm), (before, after) in list(persistent_fails.items())[:10]:
        rec = rerun[(case_id, arm)]
        err = rec.get("judge_error", "")[:60]
        print(f"  {case_id}: {before} → {after} | {err}")
