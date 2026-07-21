#!/usr/bin/env python3
"""
Run component-wise ablation study with LLM-judge scoring.

Arms:
- full_system
- medgemma
- gemini_vision
- llama_vision

Outputs:
- outputs/ablation/<run_id>/per_case.jsonl
- outputs/ablation/<run_id>/per_case.json
- outputs/ablation/<run_id>/run_meta.json
"""

import argparse
import csv
import io
import json
import logging
import os
import subprocess
import sys
import time
import uuid
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from component_ablation_common import (
    CaseResult,
    dataclass_to_dict,
    validate_judge_result,
    write_json,
    write_jsonl,
)
from llm_component_judge import score_case


warnings.filterwarnings(
    "ignore",
    message=".*UnsupportedFieldAttributeWarning.*",
)
warnings.filterwarnings(
    "ignore",
    message=r"The 'repr' attribute with value False was provided to the `Field\(\)` function.*",
)
warnings.filterwarnings(
    "ignore",
    message=r"The 'frozen' attribute with value True was provided to the `Field\(\)` function.*",
)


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


def setup_logger(out_root: Path, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("ablation_runner")
    logger.handlers.clear()
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(out_root / "run.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    return logger


def configure_third_party_logs(level: str = "WARNING") -> None:
    target_level = getattr(logging, level.upper(), logging.WARNING)
    noisy_loggers = [
        "httpx",
        "httpcore",
        "chromadb",
        "chromadb.telemetry.product.posthog",
        "sentence_transformers",
        "backend_hf.medai_agent_module",
        "urllib3",
    ]
    for name in noisy_loggers:
        logging.getLogger(name).setLevel(target_level)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Component ablation runner")
    parser.add_argument("--test-csv", default="balanced_augmented_dataset/test.csv")
    parser.add_argument("--checkpoints", default="./models")
    parser.add_argument("--models", default="maxvit,yolo,hypercolumn_cbam_densenet169,rad_dino")
    parser.add_argument("--max-samples", type=int, default=0, help="0 means full test split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--judge-provider",
        choices=["gemini", "ollama"],
        default="gemini",
        help="Judge LLM provider: 'gemini'=Google Gemini API, 'ollama'=local Ollama instance",
    )
    parser.add_argument(
        "--judge-model",
        default="",
        help="Judge model name. Defaults: gemini-3.1-flash-lite-preview (Gemini), qwen3.5:9b (Ollama). Ollama options: qwen3.5:9b, llama3.1:8b, mistral:7b, gemma3:12b",
    )
    parser.add_argument(
        "--secondary-judge-provider",
        choices=["", "gemini", "ollama"],
        default="",
        help="Optional second judge provider for consensus scoring",
    )
    parser.add_argument(
        "--secondary-judge-model",
        default="",
        help="Optional second judge model (required when secondary provider is set)",
    )
    parser.add_argument(
        "--judge-blind-mode",
        choices=["off", "redact"],
        default="redact",
        help="off=pass raw arm/component identity; redact=hide model-family identities from judge payload",
    )
    parser.add_argument(
        "--judge-aggregation",
        choices=["mean", "median"],
        default="median",
        help="How to aggregate Likert scores when secondary judge is enabled",
    )
    parser.add_argument("--llama-model", default="llama3.2-vision:11b")
    parser.add_argument(
        "--llama-timeout-sec",
        type=int,
        default=180,
        help="Timeout per llama_vision Ollama call in seconds",
    )
    parser.add_argument(
        "--llama-retries",
        type=int,
        default=2,
        help="Retry count for llama_vision on timeout/JSON parse failures",
    )
    parser.add_argument(
        "--judge-ollama-timeout-sec",
        type=int,
        default=180,
        help="Timeout per Ollama judge call in seconds",
    )
    parser.add_argument(
        "--judge-ollama-retries",
        type=int,
        default=2,
        help="Retry count for Ollama judge on timeout/JSON parse failures",
    )
    parser.add_argument(
        "--medgemma-timeout-sec",
        type=int,
        default=120,
        help="Timeout per MedGemma HF Spaces call in seconds",
    )
    parser.add_argument(
        "--medgemma-retries",
        type=int,
        default=1,
        help="Retry count for MedGemma HF Spaces call failures/timeouts",
    )
    parser.add_argument(
        "--speed-profile",
        choices=["balanced", "fast", "robust"],
        default="balanced",
        help="Runtime profile: balanced=default, fast=lower latency/lower robustness, robust=higher retries/timeouts",
    )
    parser.add_argument(
        "--judge-timeout-policy",
        choices=["error", "skip"],
        default="skip",
        help="On judge timeout/read-timeout: error=record as error, skip=record as skipped",
    )
    parser.add_argument(
        "--judge-payload-mode",
        choices=["compact", "full"],
        default="compact",
        help="compact=send trimmed component output to judge for speed, full=send entire component payload",
    )
    parser.add_argument(
        "--judge-max-text-chars",
        type=int,
        default=500,
        help="Max characters for any single text field in compact judge payload",
    )
    parser.add_argument("--out-dir", default="outputs/ablation")
    parser.add_argument("--arms", default="full_system,medgemma,gemini_vision,llama_vision")
    parser.add_argument("--medgemma-mode", choices=["hf_spaces", "local"], default="hf_spaces")
    parser.add_argument("--log-level", default="INFO", help="Runner log level (DEBUG, INFO, WARNING, ERROR)")
    parser.add_argument(
        "--third-party-log-level",
        default="WARNING",
        help="External library log level to reduce noise (DEBUG, INFO, WARNING, ERROR)",
    )
    parser.add_argument(
        "--show-dependency-output",
        action="store_true",
        help="Show raw stdout/stderr from dependency libraries (HF/Gradio/backend).",
    )
    return parser.parse_args()


def apply_speed_profile(args: argparse.Namespace) -> None:
    if args.speed_profile == "fast":
        args.llama_timeout_sec = min(args.llama_timeout_sec, 90)
        args.llama_retries = min(args.llama_retries, 0)
        args.judge_ollama_timeout_sec = min(args.judge_ollama_timeout_sec, 60)
        args.judge_ollama_retries = min(args.judge_ollama_retries, 0)
        args.medgemma_timeout_sec = min(args.medgemma_timeout_sec, 75)
        args.medgemma_retries = min(args.medgemma_retries, 0)
    elif args.speed_profile == "robust":
        args.llama_timeout_sec = max(args.llama_timeout_sec, 240)
        args.llama_retries = max(args.llama_retries, 2)
        args.judge_ollama_timeout_sec = max(args.judge_ollama_timeout_sec, 240)
        args.judge_ollama_retries = max(args.judge_ollama_retries, 2)
        args.medgemma_timeout_sec = max(args.medgemma_timeout_sec, 180)
        args.medgemma_retries = max(args.medgemma_retries, 2)


def is_timeout_error(msg: str) -> bool:
    lower = msg.lower()
    return any(
        token in lower
        for token in [
            "read timed out",
            "timed out",
            "timeout",
            "deadline exceeded",
        ]
    )


def resolve_path(path_str: str) -> str:
    for candidate in [path_str, os.path.join("data", path_str), os.path.join(".", path_str)]:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(path_str)


def resolve_judge_model(provider: str, specified_model: str, speed_profile: str = "balanced") -> str:
    """
    Resolve judge model name based on provider.
    If specified_model is provided, use it. Otherwise return provider-specific default.
    """
    if specified_model:
        return specified_model
    
    if provider == "gemini":
        return "gemini-3.1-flash-lite-preview"
    elif provider == "ollama":
        if speed_profile == "fast":
            return "llama3:latest"
        return "qwen3.5:9b"
    else:
        raise ValueError(f"Unknown judge provider: {provider}")


def get_ollama_installed_models(base_url: str, timeout_sec: int = 15) -> set[str]:
    import requests

    url = f"{base_url.rstrip('/')}/api/tags"
    resp = requests.get(url, timeout=timeout_sec)
    if resp.status_code != 200:
        raise RuntimeError(f"Failed to query Ollama models from {url}: HTTP {resp.status_code}")

    payload = resp.json()
    models = payload.get("models", [])
    installed = {m.get("name", "") for m in models if m.get("name")}
    return installed


def ensure_required_ollama_models(args: argparse.Namespace, arms: List[str], logger: logging.Logger) -> None:
    required: set[str] = set()

    if "llama_vision" in arms:
        required.add(args.llama_model)
    if args.judge_provider == "ollama":
        required.add(args.judge_model)
    if args.secondary_judge_provider == "ollama":
        required.add(args.secondary_judge_model)

    if not required:
        return

    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    installed = get_ollama_installed_models(base_url)
    missing = sorted(m for m in required if m not in installed)
    if missing:
        pulls = "\n".join([f"  ollama pull {m}" for m in missing])
        raise RuntimeError(
            "Missing required Ollama models before run starts: "
            + ", ".join(missing)
            + "\nInstall them first, for example:\n"
            + pulls
        )
    logger.info("[OLLAMA] Preflight OK | base_url=%s | required_models=%s", base_url, sorted(required))


def load_rows(test_csv: str, max_samples: int) -> List[Tuple[str, int]]:
    csv_candidates = [
        test_csv,
        os.path.join("balanced_augmented_dataset", test_csv),
        os.path.join("data", test_csv),
        os.path.join("data", "balanced_augmented_dataset", test_csv),
    ]

    csv_path = None
    for candidate in csv_candidates:
        if os.path.exists(candidate):
            csv_path = candidate
            break

    if csv_path is None:
        raise FileNotFoundError(
            "Could not find test CSV. Tried: "
            + ", ".join(csv_candidates)
            + ". Use --test-csv balanced_augmented_dataset/test.csv or an absolute path."
        )

    rows: List[Tuple[str, int]] = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append((row["image_path"], int(row["label"])))
            if max_samples and len(rows) >= max_samples:
                break
    return rows


def load_vision_stack(checkpoints: str, model_csv: str, show_dependency_output: bool = False):
    if show_dependency_output:
        from src.medai import app as medai_app
    else:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            from src.medai import app as medai_app

    device = medai_app.get_device()
    selected_models = [m.strip() for m in model_csv.split(",") if m.strip()]
    if show_dependency_output:
        models = medai_app.load_models(checkpoints, selected_models, device)
    else:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            models = medai_app.load_models(checkpoints, selected_models, device)
    transforms = medai_app.get_transforms(medai_app.IMG_SIZE)
    return medai_app, device, models, transforms


def infer_prediction(medai_app, device, models, transforms, image: Image.Image) -> Dict[str, Any]:
    import numpy as np
    import torch

    def is_hypercolumn(name: str) -> bool:
        lname = name.lower()
        return "hypercolumn" in lname or "cbam" in lname

    def model_probs_single(name, model, pil_img, tensor, dev):
        if medai_app.is_yolo_model(model):
            return model.predict_pil(pil_img)
        if medai_app.is_rad_dino_model(name):
            rad_tensor = medai_app.get_rad_dino_input_tensor(pil_img, dev)
            with torch.no_grad():
                logits = model(rad_tensor)
            return torch.softmax(logits, dim=1).cpu().numpy()[0]
        with torch.no_grad():
            logits = model(tensor)
        return torch.softmax(logits, dim=1).cpu().numpy()[0]

    tensor = transforms(image).unsqueeze(0).to(device)
    model_names = list(models.keys())
    probs = []
    individual_predictions = {}

    for name in model_names:
        model = models[name]
        pr = model_probs_single(name, model, image, tensor, device)
        probs.append(pr)
        idx = int(pr.argmax())
        individual_predictions[name] = {
            "class": medai_app.CLASS_NAMES[idx],
            "confidence": float(pr[idx]),
        }

    model_probs_arr = np.stack(probs)
    weights = np.array([1.5 if is_hypercolumn(n) else 1.0 for n in model_names], dtype=np.float32)
    weights = weights / weights.sum()
    avg_probs = (model_probs_arr * weights[:, None]).sum(axis=0)

    pred_idx = int(avg_probs.argmax())
    return {
        "prediction": medai_app.CLASS_NAMES[pred_idx],
        "confidence": float(avg_probs[pred_idx]),
        "all_probabilities": {medai_app.CLASS_NAMES[i]: float(avg_probs[i]) for i in range(len(avg_probs))},
        "individual_predictions": individual_predictions,
    }


def run_medgemma_component(
    image: Image.Image,
    prediction: str,
    confidence: float,
    mode: str,
    timeout_sec: int,
    max_retries: int,
    show_dependency_output: bool = False,
) -> Dict[str, Any]:
    from backend_hf.medai_agent_module import CriticAgent
    from backend_hf.app import MEDICAL_KNOWLEDGE_BASE

    critic = CriticAgent(mode=mode, request_timeout_sec=timeout_sec, max_retries=max_retries)
    context_def = MEDICAL_KNOWLEDGE_BASE.get(prediction, {}).get("definition", f"{prediction} fracture")
    if show_dependency_output:
        review = critic.review_diagnosis(
            image=image,
            prediction_label=prediction,
            prediction_confidence=confidence,
            context_definition=context_def,
        )
    else:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            review = critic.review_diagnosis(
                image=image,
                prediction_label=prediction,
                prediction_confidence=confidence,
                context_definition=context_def,
            )
    return {
        "component": "medgemma",
        "verdict": review.get("verdict"),
        "confidence": review.get("critic_confidence"),
        "explanation": review.get("explanation", ""),
        "raw": review,
    }


def run_gemini_vision_component(image: Image.Image, prediction: str, confidence: float) -> Dict[str, Any]:
    from backend_hf.app import EducationalAgent

    agent = EducationalAgent()
    # Grad-CAM image is optional in this code path; for component evaluation,
    # pass the original image to exercise the vision-capable generator interface.
    edu = agent.translate(prediction, confidence, image=image, gradcam_image=image)
    return {
        "component": "gemini_vision",
        "patient_summary": edu.get("patient_summary", ""),
        "severity_layman": edu.get("severity_layman", ""),
        "next_steps_action_plan": edu.get("next_steps_action_plan", ""),
        "raw": edu,
    }


def _parse_json_content(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def run_llama_vision_component(
    image: Image.Image,
    prediction: str,
    confidence: float,
    model_name: str,
    timeout_sec: int,
    max_retries: int,
) -> Dict[str, Any]:
    import base64
    import io
    import time
    import requests

    prompt = (
        "You are a medical AI assistant for patient communication. "
        "Given an X-ray and provisional diagnosis context, return ONLY JSON with keys: "
        "patient_summary, severity_layman, next_steps_action_plan. "
        f"Diagnosis: {prediction}. Confidence: {confidence:.4f}."
    )

    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    image_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(
                f"{base_url}/api/chat",
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt, "images": [image_b64]}],
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
                timeout=timeout_sec,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Ollama llama vision failed with {resp.status_code}: {resp.text[:300]}")

            payload = resp.json()
            content = payload.get("message", {}).get("content", "")
            obj = _parse_json_content(content)
            break
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise RuntimeError(f"Ollama llama vision failed after {max_retries + 1} attempts: {exc}")
            time.sleep(min(1.5 * (attempt + 1), 4.0))

    if last_exc is not None and 'obj' not in locals():
        raise RuntimeError(f"Ollama llama vision failed: {last_exc}")
    return {
        "component": "llama_vision",
        "patient_summary": obj.get("patient_summary", ""),
        "severity_layman": obj.get("severity_layman", ""),
        "next_steps_action_plan": obj.get("next_steps_action_plan", ""),
        "raw": obj,
    }


def run_full_system_component(
    image: Image.Image,
    prediction: str,
    confidence: float,
    llama_model: str,
    medgemma_mode: str,
    medgemma_timeout_sec: int,
    medgemma_retries: int,
    show_dependency_output: bool = False,
) -> Dict[str, Any]:
    edu = run_gemini_vision_component(image, prediction, confidence)
    critic = run_medgemma_component(
        image,
        prediction,
        confidence,
        medgemma_mode,
        timeout_sec=medgemma_timeout_sec,
        max_retries=medgemma_retries,
        show_dependency_output=show_dependency_output,
    )
    return {
        "component": "full_system",
        "prediction": prediction,
        "confidence": confidence,
        "gemini_vision": edu,
        "medgemma": critic,
        "llama_reference_model": llama_model,
    }


def build_judge_payload(
    arm: str,
    case_id: str,
    true_label: str,
    predicted_label: str,
    predicted_confidence: float,
    component_output: Dict[str, Any],
    blind_mode: str,
    payload_mode: str,
    max_text_chars: int,
) -> Dict[str, Any]:
    prepared_output = component_output
    if payload_mode == "compact":
        prepared_output = compact_component_output_for_judge(component_output, max_text_chars)

    if blind_mode == "redact":
        safe_output = sanitize_for_blind_judging(prepared_output)
    else:
        safe_output = prepared_output

    return {
        "arm": arm if blind_mode == "off" else "arm_redacted",
        "case_id": case_id,
        "true_label": true_label,
        "predicted_label": predicted_label,
        "predicted_confidence": predicted_confidence,
        "component_output": safe_output,
        "rubric": {
            "technical_accuracy_likert": "1=poor technical quality, 5=excellent",
            "patient_readability_likert": "1=hard to understand, 5=clear and actionable",
            "factors": ["technical", "medical", "correctness", "patient_readability"],
        },
    }


def _redact_identity_text(text: str) -> str:
    token_map = {
        "gemini_vision": "arm_x",
        "medgemma": "arm_y",
        "llama_vision": "arm_z",
        "full_system": "arm_full",
        "gemini": "provider_a",
        "llama": "provider_b",
        "ollama": "provider_b",
    }
    out = text
    for src, dst in token_map.items():
        out = out.replace(src, dst)
        out = out.replace(src.upper(), dst.upper())
        out = out.replace(src.title(), dst.title())
    return out


def _truncate_text(value: Any, max_chars: int) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def compact_component_output_for_judge(component_output: Dict[str, Any], max_chars: int) -> Dict[str, Any]:
    component = component_output.get("component", "unknown")

    if component == "medgemma":
        return {
            "component": "medgemma",
            "verdict": component_output.get("verdict"),
            "confidence": component_output.get("confidence"),
            "explanation": _truncate_text(component_output.get("explanation", ""), max_chars),
        }

    if component in {"gemini_vision", "llama_vision"}:
        return {
            "component": component,
            "patient_summary": _truncate_text(component_output.get("patient_summary", ""), max_chars),
            "severity_layman": _truncate_text(component_output.get("severity_layman", ""), max_chars),
            "next_steps_action_plan": _truncate_text(component_output.get("next_steps_action_plan", ""), max_chars),
        }

    if component == "full_system":
        gem = component_output.get("gemini_vision", {})
        med = component_output.get("medgemma", {})
        return {
            "component": "full_system",
            "prediction": component_output.get("prediction"),
            "confidence": component_output.get("confidence"),
            "gemini_vision": {
                "patient_summary": _truncate_text(gem.get("patient_summary", ""), max_chars),
                "severity_layman": _truncate_text(gem.get("severity_layman", ""), max_chars),
                "next_steps_action_plan": _truncate_text(gem.get("next_steps_action_plan", ""), max_chars),
            },
            "medgemma": {
                "verdict": med.get("verdict"),
                "confidence": med.get("confidence"),
                "explanation": _truncate_text(med.get("explanation", ""), max_chars),
            },
        }

    compact: Dict[str, Any] = {}
    for k, v in component_output.items():
        if isinstance(v, str):
            compact[k] = _truncate_text(v, max_chars)
        elif isinstance(v, (int, float, bool)) or v is None:
            compact[k] = v
    if "component" not in compact:
        compact["component"] = component
    return compact


def sanitize_for_blind_judging(obj: Any) -> Any:
    if isinstance(obj, dict):
        redacted = {}
        for k, v in obj.items():
            k2 = _redact_identity_text(str(k))
            redacted[k2] = sanitize_for_blind_judging(v)
        return redacted
    if isinstance(obj, list):
        return [sanitize_for_blind_judging(x) for x in obj]
    if isinstance(obj, str):
        return _redact_identity_text(obj)
    return obj


def aggregate_two_judges(j1: Dict[str, Any], j2: Dict[str, Any], mode: str) -> Dict[str, Any]:
    t1 = int(j1["technical_accuracy_likert"])
    t2 = int(j2["technical_accuracy_likert"])
    p1 = int(j1["patient_readability_likert"])
    p2 = int(j2["patient_readability_likert"])

    if mode == "mean":
        tech = int(round((t1 + t2) / 2.0))
        read = int(round((p1 + p2) / 2.0))
    else:
        tech = int(round(float(sorted([t1, t2])[0] + sorted([t1, t2])[1]) / 2.0))
        read = int(round(float(sorted([p1, p2])[0] + sorted([p1, p2])[1]) / 2.0))

    f1 = j1.get("factor_explanations", {})
    f2 = j2.get("factor_explanations", {})
    return {
        "technical_accuracy_likert": tech,
        "patient_readability_likert": read,
        "factor_explanations": {
            "technical": f"J1: {str(f1.get('technical', ''))} || J2: {str(f2.get('technical', ''))}",
            "medical": f"J1: {str(f1.get('medical', ''))} || J2: {str(f2.get('medical', ''))}",
            "correctness": f"J1: {str(f1.get('correctness', ''))} || J2: {str(f2.get('correctness', ''))}",
            "patient_readability": f"J1: {str(f1.get('patient_readability', ''))} || J2: {str(f2.get('patient_readability', ''))}",
        },
    }


def main() -> None:
    args = parse_args()
    apply_speed_profile(args)
    
    # Resolve judge models with provider-aware defaults
    args.judge_model = resolve_judge_model(args.judge_provider, args.judge_model, args.speed_profile)
    if args.secondary_judge_provider:
        if not args.secondary_judge_model:
            args.secondary_judge_model = resolve_judge_model(args.secondary_judge_provider, "", args.speed_profile)
    
    if args.secondary_judge_provider and not args.secondary_judge_model:
        raise ValueError("--secondary-judge-model is required when --secondary-judge-provider is set")

    run_id = f"ablation_{uuid.uuid4().hex[:10]}"
    out_root = Path(args.out_dir) / run_id
    out_root.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(out_root, args.log_level)
    configure_third_party_logs(args.third_party_log_level)
    logger.info("[INIT] Run started | run_id=%s", run_id)
    logger.info(
        "[INIT] Config | test_csv=%s | max_samples=%s | arms=%s | judge=%s/%s | llama=%s",
        args.test_csv,
        args.max_samples,
        args.arms,
        args.judge_provider,
        args.judge_model,
        args.llama_model,
    )
    logger.info(
        "[INIT] Runtime controls | profile=%s | medgemma_timeout=%ss retries=%d | llama_timeout=%ss retries=%d | judge_ollama_timeout=%ss retries=%d | judge_timeout_policy=%s",
        args.speed_profile,
        args.medgemma_timeout_sec,
        args.medgemma_retries,
        args.llama_timeout_sec,
        args.llama_retries,
        args.judge_ollama_timeout_sec,
        args.judge_ollama_retries,
        args.judge_timeout_policy,
    )
    logger.info(
        "[INIT] Judge options | blind_mode=%s | secondary_judge=%s/%s | aggregation=%s",
        args.judge_blind_mode,
        args.secondary_judge_provider or "none",
        args.secondary_judge_model or "none",
        args.judge_aggregation,
    )
    logger.info(
        "[INIT] Judge payload | mode=%s | max_text_chars=%d",
        args.judge_payload_mode,
        args.judge_max_text_chars,
    )

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    logger.info("[ARMS] Active arms=%s", arms)
    ensure_required_ollama_models(args, arms, logger)

    rows = load_rows(args.test_csv, args.max_samples)
    logger.info("[DATA] Loaded %d case(s)", len(rows))

    medai_app, device, models, transforms = load_vision_stack(
        args.checkpoints,
        args.models,
        show_dependency_output=args.show_dependency_output,
    )
    logger.info("[MODELS] Loaded models=%s | device=%s", list(models.keys()), device)

    per_case_rows: List[Dict[str, Any]] = []

    total_records = len(rows) * len(arms)
    completed_records = 0
    success_records = 0
    error_records = 0
    skipped_records = 0

    for i, (img_path_raw, label_idx) in enumerate(rows):
        logger.info("[CASE %d/%d] Loading image=%s", i + 1, len(rows), img_path_raw)
        img_path = resolve_path(img_path_raw)
        image = Image.open(img_path).convert("RGB")
        logger.info("[CASE %d/%d] Running ensemble inference", i + 1, len(rows))
        pred = infer_prediction(medai_app, device, models, transforms, image)

        case_id = f"case_{i:05d}"
        true_label = CLASS_NAMES[label_idx]
        predicted_label = pred["prediction"]
        predicted_conf = float(pred["confidence"])

        for arm in arms:
            start = time.time()
            err = ""
            component_output: Dict[str, Any] = {}
            component_status = "success"
            judge_status = "success"
            logger.info(
                "[CASE %d/%d][ARM %s] Start | pred=%s (%.4f)",
                i + 1,
                len(rows),
                arm,
                predicted_label,
                predicted_conf,
            )

            try:
                if arm == "full_system":
                    component_output = run_full_system_component(
                        image,
                        predicted_label,
                        predicted_conf,
                        args.llama_model,
                        args.medgemma_mode,
                        args.medgemma_timeout_sec,
                        args.medgemma_retries,
                        show_dependency_output=args.show_dependency_output,
                    )
                elif arm == "medgemma":
                    component_output = run_medgemma_component(
                        image,
                        predicted_label,
                        predicted_conf,
                        args.medgemma_mode,
                        timeout_sec=args.medgemma_timeout_sec,
                        max_retries=args.medgemma_retries,
                        show_dependency_output=args.show_dependency_output,
                    )
                elif arm == "gemini_vision":
                    component_output = run_gemini_vision_component(image, predicted_label, predicted_conf)
                elif arm == "llama_vision":
                    component_output = run_llama_vision_component(
                        image,
                        predicted_label,
                        predicted_conf,
                        args.llama_model,
                        timeout_sec=args.llama_timeout_sec,
                        max_retries=args.llama_retries,
                    )
                else:
                    raise ValueError(f"Unsupported arm: {arm}")

                judge_payload = build_judge_payload(
                    arm,
                    case_id,
                    true_label,
                    predicted_label,
                    predicted_conf,
                    component_output,
                    args.judge_blind_mode,
                    args.judge_payload_mode,
                    args.judge_max_text_chars,
                )
                judge_raw = score_case(
                    judge_payload,
                    args.judge_provider,
                    args.judge_model,
                    ollama_timeout_sec=args.judge_ollama_timeout_sec,
                    ollama_retries=args.judge_ollama_retries,
                )
                if args.secondary_judge_provider:
                    judge_raw_2 = score_case(
                        judge_payload,
                        args.secondary_judge_provider,
                        args.secondary_judge_model,
                        ollama_timeout_sec=args.judge_ollama_timeout_sec,
                        ollama_retries=args.judge_ollama_retries,
                    )
                    judge_raw = aggregate_two_judges(judge_raw, judge_raw_2, args.judge_aggregation)
                judge = validate_judge_result(judge_raw)

                record = CaseResult(
                    run_id=run_id,
                    arm=arm,
                    case_id=case_id,
                    image_path=img_path_raw,
                    true_label=true_label,
                    predicted_label=predicted_label,
                    predicted_confidence=predicted_conf,
                    component_output=component_output,
                    judge=judge,
                    latency_ms=(time.time() - start) * 1000.0,
                    error="",
                    component_status=component_status,
                    judge_status=judge_status,
                )
            except Exception as exc:
                err = str(exc)
                if "not found" in err.lower() or "404" in err:
                    component_status = "skipped"
                    judge_status = "skipped"
                elif args.judge_timeout_policy == "skip" and is_timeout_error(err):
                    component_status = "success" if component_output else "error"
                    judge_status = "skipped"
                else:
                    component_status = "success" if component_output else "error"
                    judge_status = "error"
                fallback_judge = {
                    "technical_accuracy_likert": 1,
                    "patient_readability_likert": 1,
                    "factor_explanations": {
                        "technical": f"Evaluation error: {err}",
                        "medical": f"Evaluation error: {err}",
                        "correctness": f"Evaluation error: {err}",
                        "patient_readability": f"Evaluation error: {err}",
                    },
                }
                judge = validate_judge_result(fallback_judge)
                record = CaseResult(
                    run_id=run_id,
                    arm=arm,
                    case_id=case_id,
                    image_path=img_path_raw,
                    true_label=true_label,
                    predicted_label=predicted_label,
                    predicted_confidence=predicted_conf,
                    component_output=component_output,
                    judge=judge,
                    latency_ms=(time.time() - start) * 1000.0,
                    error=err,
                    component_status=component_status,
                    judge_status=judge_status,
                )

            latency_ms = (time.time() - start) * 1000.0
            record.latency_ms = latency_ms

            if record.judge_status == "success":
                success_records += 1
            elif record.judge_status == "skipped":
                skipped_records += 1
            else:
                error_records += 1

            completed_records += 1

            logger.info(
                "[CASE %d/%d][ARM %s] Done | component_status=%s | judge_status=%s | latency_ms=%.1f",
                i + 1,
                len(rows),
                arm,
                record.component_status,
                record.judge_status,
                record.latency_ms,
            )
            if record.error:
                logger.warning("[CASE %d/%d][ARM %s] Error | %s", i + 1, len(rows), arm, record.error[:300])

            logger.info(
                "[PROGRESS] %d/%d records | success=%d | error=%d | skipped=%d",
                completed_records,
                total_records,
                success_records,
                error_records,
                skipped_records,
            )

            per_case_rows.append(dataclass_to_dict(record))

    logger.info("[WRITE] Writing per-case artifacts to %s", out_root)
    write_jsonl(out_root / "per_case.jsonl", per_case_rows)
    write_json(out_root / "per_case.json", {"run_id": run_id, "rows": per_case_rows})
    write_json(
        out_root / "run_meta.json",
        {
            "run_id": run_id,
            "arms": arms,
            "num_cases": len(rows),
            "records": len(per_case_rows),
            "judge_provider": args.judge_provider,
            "judge_model": args.judge_model,
            "secondary_judge_provider": args.secondary_judge_provider,
            "secondary_judge_model": args.secondary_judge_model,
            "judge_blind_mode": args.judge_blind_mode,
            "judge_aggregation": args.judge_aggregation,
            "llama_model": args.llama_model,
            "llama_timeout_sec": args.llama_timeout_sec,
            "llama_retries": args.llama_retries,
            "judge_ollama_timeout_sec": args.judge_ollama_timeout_sec,
            "judge_ollama_retries": args.judge_ollama_retries,
            "medgemma_timeout_sec": args.medgemma_timeout_sec,
            "medgemma_retries": args.medgemma_retries,
            "speed_profile": args.speed_profile,
            "judge_timeout_policy": args.judge_timeout_policy,
            "judge_payload_mode": args.judge_payload_mode,
            "judge_max_text_chars": args.judge_max_text_chars,
            "medgemma_mode": args.medgemma_mode,
            "checkpoints": args.checkpoints,
            "models": args.models,
            "test_csv": args.test_csv,
        },
    )
    logger.info("[DONE] Saved ablation outputs under: %s", out_root)
    logger.info(
        "[DONE] Final summary | records=%d | success=%d | error=%d | skipped=%d",
        completed_records,
        success_records,
        error_records,
        skipped_records,
    )

    logger.info("[ANALYSIS] Starting analysis of ablation results...")
    try:
        analyze_script = THIS_DIR / "analyze_component_ablation.py"
        result = subprocess.run(
            [sys.executable, str(analyze_script), "--run-dir", str(out_root)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode == 0:
            logger.info("[ANALYSIS] Analysis completed successfully")
            for line in result.stdout.split("\n"):
                if line.strip():
                    logger.info("[ANALYSIS] %s", line)
        else:
            logger.error("[ANALYSIS] Analysis failed with return code %d", result.returncode)
            if result.stderr:
                logger.error("[ANALYSIS] stderr: %s", result.stderr)
    except Exception as exc:
        logger.error("[ANALYSIS] Failed to run analyzer: %s", exc)


if __name__ == "__main__":
    main()
