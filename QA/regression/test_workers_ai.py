"""Offline contract tests for the opt-in Workers AI evaluation."""
from unittest.mock import Mock, patch
import json

from pipeline.workers_ai import MODEL, WorkersAI, Unavailable
from QA.workers_ai_check import check


def _client(**options):
    return WorkersAI("a"*32, "placeholder", free_account=True, **options)


def _response():
    content = json.dumps(dict(is_valid=True, suspicious=False, tech_fit=97, experience_fit=91,
                              role_evidence="Develop Python and SQL services.",
                              cv_evidence="Built Python and SQL services as an intern.",
                              gap_evidence="", verdict="Skill match"))
    response = Mock(status_code=200)
    response.json.return_value = dict(
        model=MODEL, usage=dict(prompt_tokens=3000, completion_tokens=500),
        choices=[dict(finish_reason="stop", message=dict(content=content))],
    )
    return response


def _stops(call, reason):
    try:
        call()
    except Unavailable as exc:
        assert str(exc) == reason
        assert "placeholder" not in str(exc)
    else:
        raise AssertionError("Expected a bounded failure")


def test_no_free_confirmation_or_credentials_no_call():
    with patch("pipeline.workers_ai.requests.post") as post:
        _stops(lambda: WorkersAI("a"*32, "placeholder"), "configuration")
        _stops(lambda: WorkersAI("a"*32, "", free_account=True), "configuration")
        _stops(lambda: WorkersAI("../wrong", "placeholder", free_account=True), "configuration")
        _stops(lambda: _client().request("a"*16001), "prompt_size")
        post.assert_not_called()


def test_synthetic_check_is_capped_and_verifies_model_evidence():
    client = _client()
    with patch("pipeline.workers_ai.requests.post", return_value=_response()) as post:
        results = check(client)
        _stops(lambda: client.request("seventh"), "budget")
        assert post.call_count == results["parsed"] == results["model_reported"] == 6
        assert results["missed"] == results["wrong_confirmations"] == results["unsupported_quotes"] == 0
        assert round(client.estimated_neurons, 1) == 777.3
        assert post.call_args.kwargs["allow_redirects"] is False
        assert post.call_args.kwargs["json"]["model"] == MODEL
        assert post.call_args.args[0].startswith("https://api.cloudflare.com/client/v4/accounts/")


def test_redirect_quota_and_schema_errors_stop_without_retry():
    for code in (302, 402, 429, 503):
        client = _client()
        with patch("pipeline.workers_ai.requests.post", return_value=Mock(status_code=code)) as post:
            _stops(lambda: client.request("demo"), f"http_{code}")
            _stops(lambda: client.request("demo"), "budget")
            assert post.call_count == 1
    response = _response()
    response.json.return_value["choices"][0]["message"]["content"] = "{}"
    with patch("pipeline.workers_ai.requests.post", return_value=response):
        _stops(lambda: _client().request("demo"), "schema")


def test_requested_model_is_not_reported_and_missing_metering_stops():
    response = _response()
    data = response.json.return_value
    del data["model"]
    with patch("pipeline.workers_ai.requests.post", return_value=response):
        assert _client().request("demo").model_source == "requested"
        del data["usage"]
        _stops(lambda: _client().request("demo"), "response_or_network")
