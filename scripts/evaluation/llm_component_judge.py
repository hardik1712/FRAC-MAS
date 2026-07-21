import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import requests

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from component_ablation_common import validate_judge_result


JUDGE_SCHEMA_HINT = {
    "technical_accuracy_likert": "integer 1-5",
    "patient_readability_likert": "integer 1-5",
    "factor_explanations": {
        "technical": "short rationale focused on technical quality",
        "medical": "short rationale focused on clinical framing and terminology",
        "correctness": "short rationale on agreement with true/predicted diagnosis",
        "patient_readability": "short rationale on lay readability and actionability",
    },
}


class _APIKeyRotator:
    """Round-robin API key selector for dual-key rate-limit mitigation."""
    def __init__(self):
        self.counter = 0

    def get_next_key(self) -> str:
        """Get next API key, rotating between GEMINI_API_KEY and GEMINI_API_KEY2."""
        key1 = os.environ.get("GEMINI_API_KEY", "")
        key2 = os.environ.get("GEMINI_API_KEY2", "")
        
        if not key1 and not key2:
            raise RuntimeError("At least one of GEMINI_API_KEY or GEMINI_API_KEY2 is required")
        
        if not key2:
            return key1
        
        keys = [key1, key2]
        selected = keys[self.counter % len(keys)]
        self.counter += 1
        return selected


_API_ROTATOR = _APIKeyRotator()


def _build_prompt(case_payload: Dict[str, Any]) -> str:
    return (
        "You are an evaluator for a medical AI ablation study. "
        "Return ONLY valid JSON with this schema: "
        f"{json.dumps(JUDGE_SCHEMA_HINT)}. "
        "Use a strict 1-5 Likert scale where 5 is best. "
        "Assess using only the given case payload.\n\n"
        f"Case payload:\n{json.dumps(case_payload, ensure_ascii=False)}"
    )


def _parse_json_content(content: str) -> Dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        # Some models prepend/append non-JSON text despite format hints.
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(content[start : end + 1])
        raise


def _judge_with_gemini(prompt: str, model_name: str) -> Dict[str, Any]:
    api_key = _API_ROTATOR.get_next_key()

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "topP": 0.95,
            "responseMimeType": "application/json",
        },
    }
    resp = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=40)
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini judge failed with status {resp.status_code}: {resp.text[:300]}")

    data = resp.json()
    if "candidates" not in data or not data["candidates"]:
        raise RuntimeError("Gemini judge returned no candidates")

    text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    return _parse_json_content(text)


def _judge_with_ollama(prompt: str, model_name: str, timeout_sec: int = 180, max_retries: int = 2) -> Dict[str, Any]:
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    url = f"{base_url}/api/chat"
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.0},
    }
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(url, json=payload, timeout=timeout_sec)
            if resp.status_code != 200:
                raise RuntimeError(f"Ollama judge failed with status {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            content = data.get("message", {}).get("content", "")
            if not content:
                raise RuntimeError("Ollama judge returned empty content")
            return _parse_json_content(content)
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            time.sleep(min(1.5 * (attempt + 1), 4.0))
    raise RuntimeError(f"Ollama judge failed after {max_retries + 1} attempts: {last_exc}")


def score_case(
    case_payload: Dict[str, Any],
    provider: str,
    model_name: str,
    ollama_timeout_sec: int = 180,
    ollama_retries: int = 2,
) -> Dict[str, Any]:
    prompt = _build_prompt(case_payload)

    if provider == "gemini":
        raw = _judge_with_gemini(prompt, model_name)
    elif provider == "ollama":
        raw = _judge_with_ollama(
            prompt,
            model_name,
            timeout_sec=ollama_timeout_sec,
            max_retries=ollama_retries,
        )
    else:
        raise ValueError(f"Unsupported judge provider: {provider}")

    judge = validate_judge_result(raw)
    return {
        "technical_accuracy_likert": judge.technical_accuracy_likert,
        "patient_readability_likert": judge.patient_readability_likert,
        "factor_explanations": {
            "technical": judge.factor_explanations.technical,
            "medical": judge.factor_explanations.medical,
            "correctness": judge.factor_explanations.correctness,
            "patient_readability": judge.factor_explanations.patient_readability,
        },
    }
