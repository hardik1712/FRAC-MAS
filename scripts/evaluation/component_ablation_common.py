import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


LIKERT_MIN = 1
LIKERT_MAX = 5


@dataclass
class FactorExplanations:
    technical: str
    medical: str
    correctness: str
    patient_readability: str


@dataclass
class JudgeResult:
    technical_accuracy_likert: int
    patient_readability_likert: int
    factor_explanations: FactorExplanations


@dataclass
class CaseResult:
    run_id: str
    arm: str
    case_id: str
    image_path: str
    true_label: str
    predicted_label: str
    predicted_confidence: float
    component_output: Dict[str, Any]
    judge: JudgeResult
    latency_ms: float
    error: str
    component_status: str = "success"
    judge_status: str = "success"


def now_utc_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"


def validate_judge_result(payload: Dict[str, Any]) -> JudgeResult:
    ta = int(payload["technical_accuracy_likert"])
    pr = int(payload["patient_readability_likert"])
    if ta < LIKERT_MIN or ta > LIKERT_MAX:
        raise ValueError(f"technical_accuracy_likert out of range: {ta}")
    if pr < LIKERT_MIN or pr > LIKERT_MAX:
        raise ValueError(f"patient_readability_likert out of range: {pr}")

    factors = payload["factor_explanations"]
    required = ["technical", "medical", "correctness", "patient_readability"]
    for key in required:
        if key not in factors or not str(factors[key]).strip():
            raise ValueError(f"missing/empty factor explanation: {key}")

    return JudgeResult(
        technical_accuracy_likert=ta,
        patient_readability_likert=pr,
        factor_explanations=FactorExplanations(
            technical=str(factors["technical"]).strip(),
            medical=str(factors["medical"]).strip(),
            correctness=str(factors["correctness"]).strip(),
            patient_readability=str(factors["patient_readability"]).strip(),
        ),
    )


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def dataclass_to_dict(obj: Any) -> Dict[str, Any]:
    return asdict(obj)
