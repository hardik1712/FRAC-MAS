#!/usr/bin/env python3
"""
Aggregate ablation outputs into summary CSV, statistical JSON report, and plots.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze component ablation outputs")
    parser.add_argument("--run-dir", required=True, help="Path to outputs/ablation/<run_id>")
    return parser.parse_args()


def bootstrap_ci(values: np.ndarray, n_bootstrap: int = 5000, seed: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    samples = [rng.choice(values, size=n, replace=True).mean() for _ in range(n_bootstrap)]
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"mean": float(values.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def simple_paired_permutation_test(x: np.ndarray, y: np.ndarray, n_perm: int = 5000, seed: int = 42) -> float:
    if len(x) != len(y) or len(x) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs((x - y).mean())
    diffs = x - y
    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1, 1], size=len(diffs), replace=True)
        stat = abs((diffs * signs).mean())
        if stat >= obs:
            count += 1
    return float((count + 1) / (n_perm + 1))


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)

    per_case_path = run_dir / "per_case.jsonl"
    if not per_case_path.exists():
        raise FileNotFoundError(f"Missing per-case file: {per_case_path}")

    rows = []
    with per_case_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))

    flat_rows: List[Dict] = []
    for row in rows:
        judge = row.get("judge", {})
        factors = judge.get("factor_explanations", {})
        flat_rows.append(
            {
                "run_id": row.get("run_id"),
                "arm": row.get("arm"),
                "case_id": row.get("case_id"),
                "component_status": row.get("component_status", "success"),
                "judge_status": row.get("judge_status", "success"),
                "technical_accuracy_likert": judge.get("technical_accuracy_likert"),
                "patient_readability_likert": judge.get("patient_readability_likert"),
                "technical_expl_len": len(str(factors.get("technical", ""))),
                "medical_expl_len": len(str(factors.get("medical", ""))),
                "correctness_expl_len": len(str(factors.get("correctness", ""))),
                "patient_readability_expl_len": len(str(factors.get("patient_readability", ""))),
                "latency_ms": row.get("latency_ms", 0.0),
                "has_error": 1 if row.get("error") else 0,
            }
        )

    df = pd.DataFrame(flat_rows)
    out_eval = run_dir / "summary"
    out_fig = run_dir / "figures"
    out_eval.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    grouped = []
    stats_report: Dict[str, Dict] = {}

    for arm, g in df.groupby("arm"):
        valid = g[g["judge_status"] == "success"]
        tech = valid["technical_accuracy_likert"].to_numpy(dtype=float)
        read = valid["patient_readability_likert"].to_numpy(dtype=float)
        tech_ci = bootstrap_ci(tech)
        read_ci = bootstrap_ci(read)

        grouped.append(
            {
                "arm": arm,
                "n": int(len(g)),
                "technical_mean": tech_ci["mean"],
                "technical_ci_low": tech_ci["ci_low"],
                "technical_ci_high": tech_ci["ci_high"],
                "patient_readability_mean": read_ci["mean"],
                "patient_readability_ci_low": read_ci["ci_low"],
                "patient_readability_ci_high": read_ci["ci_high"],
                "technical_expl_len_mean": float(g["technical_expl_len"].mean()),
                "medical_expl_len_mean": float(g["medical_expl_len"].mean()),
                "correctness_expl_len_mean": float(g["correctness_expl_len"].mean()),
                "patient_readability_expl_len_mean": float(g["patient_readability_expl_len"].mean()),
                "latency_ms_mean": float(g["latency_ms"].mean()),
                "error_rate": float((g["judge_status"] != "success").mean()),
                "valid_n": int(len(valid)),
            }
        )
        stats_report[arm] = {
            "technical": tech_ci,
            "patient_readability": read_ci,
            "error_rate": float((g["judge_status"] != "success").mean()),
            "latency_ms_mean": float(g["latency_ms"].mean()),
            "valid_n": int(len(valid)),
        }

    summary_df = pd.DataFrame(grouped).sort_values("arm")
    summary_csv = out_eval / "aggregate_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    baseline = "full_system"
    pairwise = {}
    if baseline in set(df["arm"].unique()):
        bdf = df[(df["arm"] == baseline) & (df["judge_status"] == "success")].sort_values("case_id")
        for arm in sorted(set(df["arm"].unique())):
            if arm == baseline:
                continue
            adf = df[(df["arm"] == arm) & (df["judge_status"] == "success")].sort_values("case_id")
            merged = bdf[["case_id", "technical_accuracy_likert", "patient_readability_likert"]].merge(
                adf[["case_id", "technical_accuracy_likert", "patient_readability_likert"]],
                on="case_id",
                suffixes=("_base", "_arm"),
            )
            p_tech = simple_paired_permutation_test(
                merged["technical_accuracy_likert_base"].to_numpy(dtype=float),
                merged["technical_accuracy_likert_arm"].to_numpy(dtype=float),
            )
            p_read = simple_paired_permutation_test(
                merged["patient_readability_likert_base"].to_numpy(dtype=float),
                merged["patient_readability_likert_arm"].to_numpy(dtype=float),
            )
            pairwise[arm] = {
                "vs": baseline,
                "p_value_technical": p_tech,
                "p_value_patient_readability": p_read,
                "n_paired": int(len(merged)),
            }

    stats_path = out_eval / "statistical_report.json"
    with stats_path.open("w", encoding="utf-8") as fh:
        json.dump({"arms": stats_report, "pairwise_vs_full_system": pairwise}, fh, indent=2)

    arms = summary_df["arm"].tolist()

    tech_mean = summary_df["technical_mean"].to_numpy(dtype=float)
    tech_low = summary_df["technical_ci_low"].to_numpy(dtype=float)
    tech_high = summary_df["technical_ci_high"].to_numpy(dtype=float)
    tech_err = np.vstack((tech_mean - tech_low, tech_high - tech_mean))

    read_mean = summary_df["patient_readability_mean"].to_numpy(dtype=float)
    read_low = summary_df["patient_readability_ci_low"].to_numpy(dtype=float)
    read_high = summary_df["patient_readability_ci_high"].to_numpy(dtype=float)
    read_err = np.vstack((read_mean - read_low, read_high - read_mean))

    plt.figure(figsize=(10, 5))
    plt.bar(arms, tech_mean, yerr=tech_err, capsize=4)
    plt.ylim(1, 5)
    plt.ylabel("Likert Score")
    plt.title("Technical Accuracy by Ablation Arm (mean ± 95% CI)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(out_fig / "technical_likert_ci.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.bar(arms, read_mean, yerr=read_err, capsize=4)
    plt.ylim(1, 5)
    plt.ylabel("Likert Score")
    plt.title("Patient Readability by Ablation Arm (mean ± 95% CI)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(out_fig / "patient_readability_likert_ci.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 5))
    for arm in arms:
        vals = df[df["arm"] == arm]["technical_accuracy_likert"].to_numpy(dtype=float)
        if len(vals) > 0:
            plt.hist(vals, bins=np.arange(0.5, 6.5, 1.0), alpha=0.35, label=arm)
    plt.xticks([1, 2, 3, 4, 5])
    plt.xlabel("Likert")
    plt.ylabel("Count")
    plt.title("Technical Likert Distributions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_fig / "technical_distribution.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 5))
    for arm in arms:
        vals = df[df["arm"] == arm]["patient_readability_likert"].to_numpy(dtype=float)
        if len(vals) > 0:
            plt.hist(vals, bins=np.arange(0.5, 6.5, 1.0), alpha=0.35, label=arm)
    plt.xticks([1, 2, 3, 4, 5])
    plt.xlabel("Likert")
    plt.ylabel("Count")
    plt.title("Patient Readability Likert Distributions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_fig / "patient_readability_distribution.png", dpi=200)
    plt.close()

    print(f"Saved summary CSV: {summary_csv}")
    print(f"Saved statistical report: {stats_path}")
    print(f"Saved figures in: {out_fig}")


if __name__ == "__main__":
    main()
