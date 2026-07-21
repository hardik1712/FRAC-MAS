from scripts.evaluation.component_ablation_common import validate_judge_result


def test_validate_judge_result_accepts_valid_payload():
    payload = {
        "technical_accuracy_likert": 4,
        "patient_readability_likert": 5,
        "factor_explanations": {
            "technical": "The output is well-structured.",
            "medical": "Medical framing is mostly appropriate.",
            "correctness": "Prediction and rationale are aligned.",
            "patient_readability": "Language is clear for non-clinical users.",
        },
    }

    result = validate_judge_result(payload)
    assert result.technical_accuracy_likert == 4
    assert result.patient_readability_likert == 5
    assert result.factor_explanations.correctness.startswith("Prediction")


def test_validate_judge_result_rejects_out_of_range_likert():
    payload = {
        "technical_accuracy_likert": 0,
        "patient_readability_likert": 5,
        "factor_explanations": {
            "technical": "x",
            "medical": "x",
            "correctness": "x",
            "patient_readability": "x",
        },
    }

    try:
        validate_judge_result(payload)
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "out of range" in str(exc)
