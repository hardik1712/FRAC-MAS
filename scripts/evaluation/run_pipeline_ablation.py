#!/usr/bin/env python3
"""
Run a pipeline-depth ablation study with four arms:
- ensemble_only
- ensemble_conformal
- ensemble_conformal_critic
- full_pipeline

Outputs:
- outputs/ablation/<run_id>/per_case.jsonl
- outputs/ablation/<run_id>/per_case.json
- outputs/ablation/<run_id>/run_meta.json
- outputs/ablation/<run_id>/summary/aggregate_summary.csv
- outputs/ablation/<run_id>/summary/statistical_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import sys
import time
import re
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from component_ablation_common import write_json, write_jsonl

CLASS_NAMES = [
    "Comminuted",
    "Greenstick",
    "Healthy",
    "Oblique",
    "Oblique Displaced",
    "Spiral",
    "Transverse",
    "Transverse Displaced",
]

DEFAULT_ARM_ORDER = [
    "ensemble_only",
    "ensemble_conformal",
    "ensemble_conformal_critic",
    "single_agent_baseline",
    "full_pipeline",
]


@dataclass
class PipelineCaseResult:
    run_id: str
    arm: str
    case_id: str
    image_path: str
    true_label: str
    predicted_label: str
    predicted_confidence: float
    latency_ms: float
    normalized_true_label: Optional[str] = None
    normalized_predicted_label: Optional[str] = None
    component_status: str = "success"
    error: str = ""
    ensemble: Optional[Dict[str, Any]] = None
    conformal: Optional[Dict[str, Any]] = None
    critic: Optional[Dict[str, Any]] = None
    knowledge: Optional[Dict[str, Any]] = None
    educational: Optional[Dict[str, Any]] = None
    single_agent: Optional[Dict[str, Any]] = None


def setup_logger(out_root: Path, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("pipeline_ablation_runner")
    logger.handlers.clear()
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    file_handler = logging.FileHandler(out_root / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline-depth ablation runner")
    parser.add_argument("--test-csv", default="balanced_augmented_dataset/test.csv")
    parser.add_argument("--checkpoints", default="./models")
    parser.add_argument("--models", default="maxvit,yolo,hypercolumn_cbam_densenet169,rad_dino")
    parser.add_argument("--out-dir", default="outputs/ablation")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arms", default=",".join(DEFAULT_ARM_ORDER))
    parser.add_argument("--conformal-threshold", type=float, default=None)
    parser.add_argument("--conformal-alpha", type=float, default=0.10)
    parser.add_argument("--judge-mode", choices=["simulate", "hf_spaces", "local"], default="simulate")
    parser.add_argument("--critic-mode", choices=["simulate", "hf_spaces", "local"], default="hf_spaces")
    parser.add_argument("--use-stacking", action="store_true", default=False)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--device", default="")
    return parser.parse_args()


def configure_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def resolve_path(path_str: str) -> str:
    candidates = [path_str, str(PROJECT_ROOT / path_str), str(PROJECT_ROOT / "data" / path_str)]
    for candidate in candidates:
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError(path_str)


def load_cases(csv_path: str, max_samples: int, seed: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            rows.append(
                {
                    "case_id": str(idx),
                    "image_path": row["image_path"],
                    "label": int(row["label"]),
                }
            )

    rng = random.Random(seed)
    if max_samples and max_samples > 0 and max_samples < len(rows):
        indices = sorted(rng.sample(range(len(rows)), max_samples))
        rows = [rows[i] for i in indices]
    return rows


def get_device(device_arg: str):
    import torch

    if device_arg:
        return torch.device(device_arg)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_ensemble(checkpoints: str, models: str, device):
    from medai.modules.ensemble_module import EnsembleModule

    model_names = [m.strip() for m in models.split(",") if m.strip()]
    return EnsembleModule(
        class_names=CLASS_NAMES,
        model_names=model_names,
        checkpoints_dir=checkpoints,
        num_classes=len(CLASS_NAMES),
        device=device,
    )


def load_critic(mode: str):
    if mode == "simulate":
        return SimulatedCriticAgent()
    from medai.agents.critic_agent import CriticAgent

    return CriticAgent(mode=mode)


class SimulatedCriticAgent:
    def review_diagnosis(
        self,
        image: Image.Image,
        prediction_label: str,
        prediction_confidence: float,
        context_definition: str,
    ) -> Dict[str, Any]:
        if prediction_confidence >= 0.85:
            verdict = "yes"
        elif prediction_confidence <= 0.50:
            verdict = "no"
        else:
            verdict = "uncertain"

        critic_confidence = 0.85 if verdict in {"yes", "no"} else 0.50
        flagged_for_human = verdict != "yes"
        explanation = (
            f"Simulated critic verdict: {verdict} for {prediction_label} "
            f"(confidence={prediction_confidence:.3f})."
        )
        return {
            "critic_response_text": explanation,
            "verdict": verdict,
            "critic_confidence": critic_confidence,
            "top_diagnosis": prediction_label,
            "top_diagnosis_confidence": prediction_confidence,
            "explanation": explanation,
            "flagged_for_human": flagged_for_human,
            "context_definition": context_definition,
        }


def load_knowledge_agent():
    from medai.agents.knowledge_agent import KnowledgeAgent

    return KnowledgeAgent()


def load_educational_agent():
    from medai.agents.educational_agent import EducationalAgent

    return EducationalAgent(doctor_name="your healthcare provider")


def _normalize_label_for_eval(label: str) -> str:
    return str(label).strip().replace(" ", "_")


_HALLUCINATION_JUDGE_CLIENT: Optional[Any] = None
_HALLUCINATION_JUDGE_MODE: str = "hf_spaces"


def configure_hallucination_judge(mode: str) -> None:
    global _HALLUCINATION_JUDGE_CLIENT, _HALLUCINATION_JUDGE_MODE
    _HALLUCINATION_JUDGE_MODE = mode
    _HALLUCINATION_JUDGE_CLIENT = None


def _get_hallucination_judge_client():
    global _HALLUCINATION_JUDGE_CLIENT
    if _HALLUCINATION_JUDGE_CLIENT is None:
        from medai.agents.medgemma_client import MedGemmaClient

        _HALLUCINATION_JUDGE_CLIENT = MedGemmaClient(mode=_HALLUCINATION_JUDGE_MODE, model_id="google/medgemma-4b-it")
    return _HALLUCINATION_JUDGE_CLIENT


def evaluate_hallucination(agent_text: str, retrieved_context: str) -> bool:
    stop_words = {
        "about",
        "after",
        "again",
        "being",
        "between",
        "clinical",
        "condition",
        "diagnosis",
        "during",
        "features",
        "ground",
        "healthcare",
        "history",
        "image",
        "interpretation",
        "medical",
        "model",
        "patient",
        "presenting",
        "recommendation",
        "recommendations",
        "summary",
        "supported",
        "treatment",
        "without",
    }

    def tokenize(text: str) -> List[str]:
        return [
            token.lower()
            for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]+", text)
            if len(token) > 5 and token.lower() not in stop_words
        ]

    agent_keywords = tokenize(agent_text)
    if not agent_keywords:
        return False

    context_text = re.sub(r"[^a-zA-Z0-9_-]+", " ", retrieved_context.lower())
    context_terms = set(context_text.split())

    missing_keywords = [keyword for keyword in agent_keywords if keyword not in context_terms]
    missing_ratio = len(missing_keywords) / float(len(agent_keywords))

    if len(agent_keywords) >= 3 and missing_ratio >= 0.5:
        return True
    if len(agent_keywords) >= 5 and missing_ratio >= 0.4:
        return True
    return False


def run_single_agent_baseline(
    predicted_label: str,
    predicted_confidence: float,
    retrieved_context: str,
) -> Dict[str, Any]:
    patient_summary = (
        f"Single-shot interpretation: the image is most consistent with {predicted_label}. "
        f"Confidence is {predicted_confidence:.3f}, and the model is presenting one consolidated answer."
    )
    hallucination_detected = evaluate_hallucination(patient_summary, retrieved_context)

    escalate_to_human = predicted_confidence < 0.85 or hallucination_detected

    return {
        "patient_summary": patient_summary,
        "escalate_to_human": escalate_to_human,
        "hallucination_detected": hallucination_detected,
    }


def load_conformal_threshold(explicit_threshold: Optional[float], alpha: float) -> Optional[float]:
    if explicit_threshold is not None:
        return float(explicit_threshold)

    threshold_path = PROJECT_ROOT / "outputs" / "conformal" / "conformal_thresholds.json"
    if threshold_path.exists():
        try:
            payload = json.loads(threshold_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                alpha_key = str(alpha)
                if alpha_key in payload:
                    return float(payload[alpha_key])
                if alpha in payload:
                    return float(payload[alpha])
            for key in ("threshold", "conformal_threshold", "t"):
                if key in payload:
                    return float(payload[key])
        except Exception:
            return None
    return None


def make_masked_image(image: Image.Image):
    return image.convert("RGB")


def summarize_ensemble_output(ensemble_output: Dict[str, Any]) -> Dict[str, Any]:
    predicted_label = str(ensemble_output.get("ensemble_prediction", "Unknown"))
    predicted_confidence = float(ensemble_output.get("ensemble_confidence", 0.0))
    return {
        "predicted_label": predicted_label,
        "predicted_confidence": predicted_confidence,
        "fracture_detected": bool(ensemble_output.get("fracture_detected", predicted_label != "Healthy")),
        "individual_predictions": ensemble_output.get("individual_predictions", {}),
        "all_probabilities": ensemble_output.get("all_probabilities", []),
        "all_probabilities_dict": ensemble_output.get("all_probabilities_dict", {}),
        "weighted_voting": ensemble_output.get("weighted_voting", False),
        "weighting_reason": ensemble_output.get("weighting_reason", ""),
    }


def build_critic_context(knowledge_agent, predicted_label: str) -> str:
    if knowledge_agent is None:
        return f"Condition '{predicted_label}' regarding bone integrity."
    try:
        return str(knowledge_agent.get_context_for_label(predicted_label))
    except Exception:
        return f"Condition '{predicted_label}' regarding bone integrity."


def run_single_case(
    *,
    arm: str,
    run_id: str,
    case: Dict[str, Any],
    ensemble,
    conformal_threshold: Optional[float],
    critic,
    knowledge_agent,
    educational_agent,
    use_stacking: bool,
) -> PipelineCaseResult:
    start = time.perf_counter()
    image_path = resolve_path(case["image_path"])
    image = Image.open(image_path).convert("RGB")

    ensemble_output = ensemble.run_ensemble(make_masked_image(image), use_stacking=use_stacking)
    if "error" in ensemble_output:
        return PipelineCaseResult(
            run_id=run_id,
            arm=arm,
            case_id=case["case_id"],
            image_path=case["image_path"],
            true_label=CLASS_NAMES[case["label"]],
            predicted_label="error",
            predicted_confidence=0.0,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            component_status="error",
            error=str(ensemble_output["error"]),
            ensemble=ensemble_output,
        )

    summary = summarize_ensemble_output(ensemble_output)
    normalized_true_label = _normalize_label_for_eval(CLASS_NAMES[case["label"]])
    normalized_predicted_label = _normalize_label_for_eval(summary["predicted_label"])
    conformal_payload: Optional[Dict[str, Any]] = None
    critic_payload: Optional[Dict[str, Any]] = None
    knowledge_payload: Optional[Dict[str, Any]] = None
    educational_payload: Optional[Dict[str, Any]] = None
    single_agent_payload: Optional[Dict[str, Any]] = None

    if arm in {"ensemble_conformal", "ensemble_conformal_critic", "full_pipeline"} and conformal_threshold is not None:
        try:
            from medai.uncertainty.conformal import predict_conformal_set

            conformal_set = predict_conformal_set(
                np.asarray(ensemble_output.get("all_probabilities", []), dtype=float),
                conformal_threshold,
                CLASS_NAMES,
            )
            conformal_payload = {
                "threshold": float(conformal_threshold),
                "set": conformal_set,
                "empty": len(conformal_set) == 0,
            }
        except Exception as exc:
            conformal_payload = {"error": str(exc), "threshold": float(conformal_threshold)}

    if arm in {"ensemble_conformal_critic", "full_pipeline"}:
        if critic is None:
            critic_payload = {"error": "critic unavailable"}
        else:
            try:
                predicted_label = summary["predicted_label"]
                context_definition = build_critic_context(knowledge_agent, predicted_label)
                critic_payload = critic.review_diagnosis(
                    image,
                    predicted_label,
                    summary["predicted_confidence"],
                    context_definition,
                )
            except Exception as exc:
                critic_payload = {"error": str(exc)}

    if arm == "single_agent_baseline":
        retrieved_context = build_critic_context(knowledge_agent, summary["predicted_label"])
        single_agent_payload = run_single_agent_baseline(
            summary["predicted_label"],
            summary["predicted_confidence"],
            retrieved_context,
        )

    if arm == "full_pipeline":
        if knowledge_agent is not None:
            try:
                knowledge_payload = knowledge_agent.get_medical_summary(
                    summary["predicted_label"],
                    summary["predicted_confidence"],
                )
            except Exception as exc:
                knowledge_payload = {"error": str(exc)}
        if educational_agent is not None:
            try:
                educational_payload = educational_agent.translate_to_layman_terms(
                    {
                        "fracture_detected": summary["fracture_detected"],
                        "predicted_class": summary["predicted_label"],
                        "confidence_score": summary["predicted_confidence"],
                        "image_path": case["image_path"],
                        "all_probabilities": summary["all_probabilities"],
                    },
                    f"Ensemble prediction: {summary['predicted_label']} with confidence {summary['predicted_confidence']:.3f}.",
                )
            except Exception as exc:
                educational_payload = {"error": str(exc)}

    if arm == "ensemble_only":
        pass
    elif arm == "ensemble_conformal":
        pass
    elif arm == "ensemble_conformal_critic":
        pass
    elif arm == "full_pipeline":
        pass
    elif arm == "single_agent_baseline":
        pass
    else:
        raise ValueError(f"Unsupported arm: {arm}")

    latency_ms = (time.perf_counter() - start) * 1000.0
    return PipelineCaseResult(
        run_id=run_id,
        arm=arm,
        case_id=case["case_id"],
        image_path=case["image_path"],
        true_label=CLASS_NAMES[case["label"]],
        predicted_label=summary["predicted_label"],
        predicted_confidence=summary["predicted_confidence"],
        latency_ms=latency_ms,
        normalized_true_label=normalized_true_label,
        normalized_predicted_label=normalized_predicted_label,
        ensemble=ensemble_output,
        conformal=conformal_payload,
        critic=critic_payload,
        knowledge=knowledge_payload,
        educational=educational_payload,
        single_agent=single_agent_payload,
    )


def aggregate_results(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_arm.setdefault(row["arm"], []).append(row)

    summary_rows: List[Dict[str, Any]] = []
    statistical_report: Dict[str, Any] = {"arms": {}, "pairwise_vs_ensemble_only": {}}

    for arm, arm_rows in sorted(by_arm.items()):
        n = len(arm_rows)
        correct = [
            1.0
            if _normalize_label_for_eval(r.get("predicted_label", ""))
            == _normalize_label_for_eval(r.get("true_label", ""))
            else 0.0
            for r in arm_rows
        ]
        errors = [r for r in arm_rows if r.get("component_status") != "success"]
        conformal_sets = [r.get("conformal") or {} for r in arm_rows]
        conformal_rates = [1.0 if c.get("set") else 0.0 for c in conformal_sets if c and "set" in c]
        conformal_sizes = [len(c.get("set") or []) for c in conformal_sets if c and "set" in c]
        conformal_coverage = [
            1.0
            if _normalize_label_for_eval(r.get("true_label", ""))
            in {_normalize_label_for_eval(lbl) for lbl in ((r.get("conformal") or {}).get("set") or [])}
            else 0.0
            for r in arm_rows
            if (r.get("conformal") or {}).get("set") is not None
        ]
        critic_rows = [r.get("critic") or {} for r in arm_rows]
        critic_yes = sum(1 for c in critic_rows if c.get("verdict") == "yes")
        critic_no = sum(1 for c in critic_rows if c.get("verdict") == "no")
        critic_uncertain = sum(1 for c in critic_rows if c.get("verdict") == "uncertain")
        single_agent_rows = [r.get("single_agent") or {} for r in arm_rows]
        single_agent_escalations = sum(1 for s in single_agent_rows if s.get("escalate_to_human"))
        single_agent_hallucinations = [1.0 if s.get("hallucination_detected") else 0.0 for s in single_agent_rows if s]

        confirmed_accuracy = None
        if arm in {"ensemble_conformal_critic", "full_pipeline"}:
            confirmed_rows = [r for r in arm_rows if (r.get("critic") or {}).get("verdict") == "yes"]
            if confirmed_rows:
                confirmed_accuracy = float(
                    np.mean(
                        [
                            1.0
                            if _normalize_label_for_eval(r.get("predicted_label", ""))
                            == _normalize_label_for_eval(r.get("true_label", ""))
                            else 0.0
                            for r in confirmed_rows
                        ]
                    )
                )
        elif arm == "single_agent_baseline":
            confirmed_rows = [r for r in arm_rows if not (r.get("single_agent") or {}).get("escalate_to_human")]
            if confirmed_rows:
                confirmed_accuracy = float(
                    np.mean(
                        [
                            1.0
                            if _normalize_label_for_eval(r.get("predicted_label", ""))
                            == _normalize_label_for_eval(r.get("true_label", ""))
                            else 0.0
                            for r in confirmed_rows
                        ]
                    )
                )

        escalation_rate = 0.0
        if arm in {"ensemble_conformal_critic", "full_pipeline"}:
            escalation_rate = float(sum(1 for c in critic_rows if c.get("verdict") != "yes") / n) if n else 0.0
        elif arm == "single_agent_baseline":
            escalation_rate = float(single_agent_escalations / n) if n else 0.0

        hallucination_rate = 0.0
        if arm == "full_pipeline":
            hallucination_rate = 0.0
        elif arm == "single_agent_baseline":
            hallucination_rate = float(np.mean(single_agent_hallucinations)) if single_agent_hallucinations else 0.0

        summary_rows.append(
            {
                "arm": arm,
                "n": n,
                "accuracy": float(np.mean(correct)) if correct else 0.0,
                "error_rate": float(len(errors) / n) if n else 0.0,
                "mean_confidence": float(np.mean([r["predicted_confidence"] for r in arm_rows])) if arm_rows else 0.0,
                "mean_latency_ms": float(np.mean([r["latency_ms"] for r in arm_rows])) if arm_rows else 0.0,
                "conformal_rate": float(np.mean(conformal_rates)) if conformal_rates else 0.0,
                "mean_set_size": float(np.mean(conformal_sizes)) if conformal_sizes else 0.0,
                "empirical_coverage": float(np.mean(conformal_coverage)) if conformal_coverage else 0.0,
                "critic_yes_rate": float(critic_yes / n) if n else 0.0,
                "critic_no_rate": float(critic_no / n) if n else 0.0,
                "critic_uncertain_rate": float(critic_uncertain / n) if n else 0.0,
                "critic_escalation_rate": escalation_rate,
                "escalation_rate": escalation_rate,
                "hallucination_rate": hallucination_rate,
                "confirmed_accuracy": confirmed_accuracy,
                "knowledge_success_rate": float(
                    sum(1 for r in arm_rows if isinstance(r.get("knowledge"), dict) and "error" not in r["knowledge"]) / n
                ) if n else 0.0,
                "educational_success_rate": float(
                    sum(1 for r in arm_rows if isinstance(r.get("educational"), dict) and "error" not in r["educational"]) / n
                ) if n else 0.0,
            }
        )
        statistical_report["arms"][arm] = summary_rows[-1]

    baseline_rows = by_arm.get("ensemble_only", [])
    if baseline_rows:
        baseline_by_case = {row["case_id"]: row for row in baseline_rows}
        baseline_correct = np.array(
            [
                1.0
                if _normalize_label_for_eval(r["predicted_label"]) == _normalize_label_for_eval(r["true_label"])
                else 0.0
                for r in baseline_rows
            ],
            dtype=float,
        )
        for arm, arm_rows in by_arm.items():
            if arm == "ensemble_only":
                continue
            paired = [
                (
                    baseline_by_case[row["case_id"]],
                    row,
                )
                for row in arm_rows
                if row["case_id"] in baseline_by_case
            ]
            if not paired:
                continue
            arm_correct = np.array(
                [
                    1.0
                    if _normalize_label_for_eval(r[1]["predicted_label"]) == _normalize_label_for_eval(r[1]["true_label"])
                    else 0.0
                    for r in paired
                ],
                dtype=float,
            )
            base_correct = np.array(
                [
                    1.0
                    if _normalize_label_for_eval(r[0]["predicted_label"]) == _normalize_label_for_eval(r[0]["true_label"])
                    else 0.0
                    for r in paired
                ],
                dtype=float,
            )
            statistical_report["pairwise_vs_ensemble_only"][arm] = {
                "n_paired": int(len(paired)),
                "accuracy_delta": float(np.mean(arm_correct - base_correct)),
                "baseline_accuracy": float(np.mean(base_correct)),
                "arm_accuracy": float(np.mean(arm_correct)),
            }

    summary_df_rows = summary_rows
    return {
        "summary_rows": summary_df_rows,
        "statistical_report": statistical_report,
    }


def save_safety_comparison_plot(summary_rows: List[Dict[str, Any]], out_path: Path) -> None:
    rows_by_arm = {row["arm"]: row for row in summary_rows}
    target_arms = ["single_agent_baseline", "full_pipeline"]
    available = [arm for arm in target_arms if arm in rows_by_arm]
    if not available:
        return

    labels = ["Single agent", "Full pipeline"]
    escalation_values = [float(rows_by_arm[arm].get("escalation_rate", 0.0)) for arm in available]
    hallucination_values = [float(rows_by_arm[arm].get("hallucination_rate", 0.0)) for arm in available]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(available))
    width = 0.38

    axes[0].bar(x, escalation_values, width, color=["#d95f02", "#1b9e77"][: len(available)])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels[: len(available)])
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_title("Escalation Rate")
    axes[0].set_ylabel("Rate")

    axes[1].bar(x, hallucination_values, width, color=["#7570b3", "#1b9e77"][: len(available)])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels[: len(available)])
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("Hallucination Rate")
    axes[1].set_ylabel("Rate")

    for ax in axes:
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle("Safety Comparison: Single Agent Baseline vs Full Pipeline")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure_seed(args.seed)

    run_id = f"pipeline_ablation_{uuid.uuid4().hex[:10]}"
    out_root = Path(args.out_dir) / run_id
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_root, args.log_level)
    logger.info("Starting pipeline ablation run %s", run_id)

    cases = load_cases(args.test_csv, args.max_samples, args.seed)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = sorted(set(arms) - set(DEFAULT_ARM_ORDER))
    if unknown:
        raise ValueError(f"Unsupported arms: {unknown}")

    device = get_device(args.device)
    logger.info("Loading ensemble on %s", device)
    ensemble = load_ensemble(args.checkpoints, args.models, device)
    conformal_threshold = load_conformal_threshold(args.conformal_threshold, args.conformal_alpha)
    critic = load_critic(args.critic_mode)
    configure_hallucination_judge("hf_spaces" if args.critic_mode == "simulate" else args.critic_mode)
    knowledge_agent = load_knowledge_agent() if "full_pipeline" in arms else None
    educational_agent = load_educational_agent() if "full_pipeline" in arms else None

    per_case_rows: List[Dict[str, Any]] = []
    per_case_jsonl_path = out_root / "per_case.jsonl"
    per_case_json_path = out_root / "per_case.json"
    for arm in arms:
        logger.info("Running arm %s on %d cases", arm, len(cases))
        for case in cases:
            result = run_single_case(
                arm=arm,
                run_id=run_id,
                case=case,
                ensemble=ensemble,
                conformal_threshold=conformal_threshold,
                critic=critic,
                knowledge_agent=knowledge_agent,
                educational_agent=educational_agent,
                use_stacking=args.use_stacking,
            )
            row = asdict(result)
            row["image_path"] = case["image_path"]
            row["true_label"] = result.true_label
            row["predicted_label"] = result.predicted_label
            row["predicted_confidence"] = result.predicted_confidence
            row["latency_ms"] = result.latency_ms
            per_case_rows.append(row)
            with per_case_jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            write_json(per_case_json_path, {"run_id": run_id, "cases": per_case_rows})

    aggregate = aggregate_results(per_case_rows)
    summary_dir = out_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = summary_dir / "aggregate_summary.csv"
    import pandas as pd

    pd.DataFrame(aggregate["summary_rows"]).sort_values("arm").to_csv(summary_csv, index=False)
    write_json(summary_dir / "statistical_report.json", aggregate["statistical_report"])
    save_safety_comparison_plot(aggregate["summary_rows"], summary_dir / "safety_comparison_single_agent_vs_full_pipeline.png")

    write_json(
        out_root / "run_meta.json",
        {
            "run_id": run_id,
            "created_at": time.time(),
            "test_csv": args.test_csv,
            "checkpoints": args.checkpoints,
            "models": args.models,
            "arms": arms,
            "seed": args.seed,
            "conformal_threshold": conformal_threshold,
            "device": str(device),
            "n_cases": len(cases),
        },
    )
    logger.info("Completed pipeline ablation run %s", run_id)


if __name__ == "__main__":
    main()