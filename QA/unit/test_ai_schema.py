"""Tests for DEFAULT_AI_RESULT shape, _normalize_result, and _parse_ai_response.

The verdict schema is the contract between core_ai and every consumer (renderer,
DB, dashboard). Any silent change here would propagate to emails, GitHub Issues,
and future Stream-B web UI rows. Tests here gatekeep that contract.
"""
import json
from unittest.mock import patch

from pipeline.core_ai import (
    DEFAULT_AI_RESULT,
    _build_verdict_prompt,
    _normalize_result,
    _parse_ai_response,
    _extract_json_object,
    evaluate_job_with_ai,
    evaluate_job_with_gemini,
)


def test_default_schema_keys():
    """The schema is exactly these 10 keys. Adding without updating consumers will break things."""
    expected = {
        "is_valid", "verdict", "tech_fit", "experience_fit", "logistics_fit",
        "match_percentage", "compensation", "effort", "suspicious", "scam",
    }
    assert set(DEFAULT_AI_RESULT.keys()) == expected


def test_normalize_full_dict():
    raw = {
        "is_valid": True, "verdict": "Good fit",
        "tech_fit": 90, "experience_fit": 70, "logistics_fit": 85,
        "match_percentage": 82, "compensation": "$25/hr",
        "effort": "low", "suspicious": False, "scam": False,
    }
    r = _normalize_result(raw)
    assert r["verdict"] == "Good fit"
    assert r["is_valid"] is True
    assert r["tech_fit"] == 90
    assert r["experience_fit"] == 70
    assert r["logistics_fit"] == 85
    assert r["match_percentage"] == 82
    assert r["compensation"] == "$25/hr"
    assert r["effort"] == "low"
    assert r["suspicious"] is False
    assert r["scam"] is False


def test_normalize_missing_fields_use_defaults():
    r = _normalize_result({})
    assert r["is_valid"] is False
    assert r["verdict"] == "No verdict"
    assert r["tech_fit"] == 0
    assert r["experience_fit"] == 0
    assert r["logistics_fit"] == 0
    assert r["match_percentage"] == 0
    assert r["compensation"] == "Not stated"
    assert r["effort"] == "unknown"
    assert r["suspicious"] is False
    assert r["scam"] is False


def test_normalize_non_dict_input():
    """Strings, None, lists — anything non-dict — fall back to all defaults."""
    assert _normalize_result("nope")["match_percentage"] == 0
    assert _normalize_result(None)["match_percentage"] == 0
    assert _normalize_result(["array"])["is_valid"] is False


def test_normalize_string_numbers_are_coerced():
    raw = {
        "tech_fit": "92%", "experience_fit": "65", "logistics_fit": "90.0",
        "match_percentage": "75.4%", "suspicious": "true", "is_valid": "yes",
    }
    r = _normalize_result(raw)
    assert r["tech_fit"] == 92
    assert r["experience_fit"] == 65
    assert r["logistics_fit"] == 90
    assert r["match_percentage"] == 75
    assert r["suspicious"] is True
    assert r["is_valid"] is True


def test_normalize_drops_unknown_keys():
    """Extra fields the AI invented should NOT leak into our schema."""
    raw = {"match_percentage": 80, "extra_field": "should be dropped", "score": 999}
    r = _normalize_result(raw)
    assert "extra_field" not in r
    assert "score" not in r
    assert r["match_percentage"] == 80


def test_parse_clean_json():
    s = (
        '{"is_valid": true, "verdict": "Strong RAG match", '
        '"tech_fit": 95, "experience_fit": 80, "logistics_fit": 90, '
        '"match_percentage": 90, "compensation": "$30/hr", '
        '"effort": "low", "suspicious": false, "scam": false}'
    )
    r = _parse_ai_response(s)
    assert r["match_percentage"] == 90
    assert r["verdict"] == "Strong RAG match"


def test_parse_with_json_markdown_fence():
    s = (
        '```json\n{"is_valid": true, "verdict": "ok", '
        '"tech_fit": 50, "experience_fit": 50, "logistics_fit": 50, '
        '"match_percentage": 50, "compensation": "Unpaid", '
        '"effort": "medium", "suspicious": false}\n```'
    )
    r = _parse_ai_response(s)
    assert r["compensation"] == "Unpaid"
    assert r["effort"] == "medium"


def test_parse_with_loose_fence():
    s = (
        '```\n{"is_valid": false, "verdict": "nope", '
        '"tech_fit": 10, "experience_fit": 10, "logistics_fit": 10, '
        '"match_percentage": 10, "compensation": "Not stated", '
        '"effort": "low", "suspicious": true}\n```'
    )
    r = _parse_ai_response(s)
    assert r["suspicious"] is True
    assert r["is_valid"] is False


def test_parse_empty_raises():
    raised = False
    try:
        _parse_ai_response("")
    except ValueError:
        raised = True
    assert raised


_OLD_EXAMPLE = {
    "is_valid": True, "tech_fit": 0, "experience_fit": 0, "role_evidence": "",
    "cv_evidence": "", "gap_evidence": "", "verdict": "", "compensation": "Not stated",
    "effort": "medium", "suspicious": False,
}


def test_verdict_prompt_describes_fields_without_a_copyable_answer():
    prompt = _build_verdict_prompt({"title": "Junior Developer"}, "CV", "Posting")
    assert all(key in prompt for key in _OLD_EXAMPLE)
    assert _extract_json_object(prompt) is None


def test_unusable_ai_responses_are_not_job_rejections():
    for raw in (None, [], {}, _OLD_EXAMPLE, {"is_valid": False},
                dict(_OLD_EXAMPLE, tech_fit=None, experience_fit=80),
                dict(_OLD_EXAMPLE, tech_fit=80, experience_fit="unknown"),
                dict(_OLD_EXAMPLE, is_valid="unknown", tech_fit=80)):
        try:
            _parse_ai_response(json.dumps(raw))
        except ValueError:
            continue
        raise AssertionError(f"Scored an unusable verdict: {raw!r}")


def test_keep_explicit_negative_and_low_scores():
    negative = dict(_OLD_EXAMPLE, is_valid=False, verdict="No relevant experience")
    assert _parse_ai_response(json.dumps(negative))["tech_fit"] == 0
    low = dict(negative, tech_fit="2%", experience_fit="1")
    assert _parse_ai_response(json.dumps(low))["tech_fit"] == 2


def test_echoes_stay_retryable_on_both_review_paths():
    row = {"description_quality": "source", "title": "Junior Developer", "location": "Nablus"}
    reply = json.dumps(_OLD_EXAMPLE)
    with patch("pipeline.core_ai._prepare_posting", return_value=(row, "Build APIs.", None)), \
            patch("pipeline.core_llm.call_llm_with_fallback", return_value=reply), \
            patch("pipeline.core_llm.call_gemini_verdict", return_value=reply):
        for result, evaluated in (evaluate_job_with_ai(row, "CV", "", "fake"),
                                  evaluate_job_with_gemini(row, "CV", "fake")):
            assert not evaluated and not result.get("verdict_received")
            assert "AI Error" in result["verdict"]


# ---------------------------------------------------------------------------
# Reasoning-model hardening (gpt-oss-120b can wrap the JSON in prose).
# ---------------------------------------------------------------------------

_VERDICT_JSON = (
    '{"is_valid": true, "verdict": "Strong fit", '
    '"tech_fit": 88, "experience_fit": 72, "logistics_fit": 80, '
    '"match_percentage": 81, "compensation": "$120k", '
    '"effort": "medium", "suspicious": false, "scam": false}'
)


def test_parse_with_reasoning_preamble():
    s = (
        "We need to assess fit. The candidate has strong Python and the role "
        "is remote-friendly, so logistics are fine. Final answer:\n\n" + _VERDICT_JSON
    )
    r = _parse_ai_response(s)
    assert r["verdict"] == "Strong fit"
    assert r["match_percentage"] == 81
    assert r["is_valid"] is True


def test_parse_with_preamble_and_trailing_commentary():
    s = "Reasoning: looks good.\n" + _VERDICT_JSON + "\n\nHope that helps!"
    r = _parse_ai_response(s)
    assert r["tech_fit"] == 88
    assert r["effort"] == "medium"


def test_parse_with_fence_and_preamble():
    s = "Here is the verdict:\n```json\n" + _VERDICT_JSON + "\n```"
    r = _parse_ai_response(s)
    assert r["match_percentage"] == 81


def test_extract_json_object_balances_nested_braces_and_strings():
    # A brace inside a string value must not end the object early.
    text = 'prefix {"verdict": "great {role}", "tech_fit": 90} suffix'
    block = _extract_json_object(text)
    assert block == '{"verdict": "great {role}", "tech_fit": 90}'


def test_extract_json_object_none_when_absent():
    assert _extract_json_object("no json here") is None
    assert _extract_json_object("") is None


def test_parse_raises_when_no_json_at_all():
    raised = False
    try:
        _parse_ai_response("the model said nothing useful")
    except Exception:
        raised = True
    assert raised
