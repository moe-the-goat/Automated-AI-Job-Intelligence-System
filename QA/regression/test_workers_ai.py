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


def test_route_requires_one_exact_opt_in_and_a_free_account():
    from pipeline.workers_ai import for_approved_user
    uid = "00000000-0000-0000-0000-000000000001"
    settings = dict(CLOUDFLARE_API_TOKEN="test", CLOUDFLARE_ACCOUNT_ID="a"*32)
    with patch.dict("os.environ", settings, clear=True):
        assert for_approved_user(uid) is None
        with patch.dict("os.environ", WORKERS_AI_FREE_BACKUP="true"):
            assert for_approved_user(uid) is None
            with patch.dict("os.environ", WORKERS_AI_APPROVED_USER_ID=uid):
                assert for_approved_user(uid).remaining == 6
                assert for_approved_user(uid[:-1] + "2") is None
            with patch.dict("os.environ", WORKERS_AI_APPROVED_USER_ID="*"):
                assert for_approved_user("*") is None


def test_capacity_fallback_excludes_feedback_and_shares_six_calls_between_routes():
    import multi_user_runner as worker
    import pandas as pd
    from QA.quality_benchmark import CV, DUTY

    frame = pd.DataFrame([dict(title="Junior Backend Engineer", company="Sample", location="Nablus",
                               path_fit=True, type_fit=True, description_completeness="full",
                               description=DUTY+" Maintain services and test deployments with the platform team.",
                               job_url="https://example.org/jobs/1")])
    client = _client()
    with patch("pipeline.core_llm.call_llm_with_fallback", side_effect=RuntimeError("429 rate limit")), \
            patch("pipeline.core_llm.call_gemini_verdict", side_effect=RuntimeError("503 service unavailable")), \
            patch("pipeline.workers_ai.requests.post", return_value=_response()) as post, \
            patch("pipeline.core_llm_usage.get_tracker") as tracker:
        for idx in range(7):
            result = worker._run_ai_loop(frame, CV, provider="gemini" if idx % 2 else "cerebras_groq",
                                         groq_key="test", gemini_key="test", backup=client,
                                         preferences_for=lambda row: "PRIVATE FEEDBACK")
            if idx == 6:
                assert result.evaluation_failed.iat[0]
                continue
            assert result.verdict_received.iat[0]
            assert result.review_route.iat[0] == "cloudflare"
            assert result.review_provider.iat[0] == "Cloudflare"
            assert result.review_model.iat[0] == MODEL
            assert result.review_model_source.iat[0] == "reported"
        assert post.call_count == tracker.return_value.record.call_count == 6
        assert "PRIVATE FEEDBACK" not in str(post.call_args_list)
        tracker.return_value.record.assert_called_with("Cloudflare", MODEL, ok=True, tokens=3500)


def test_no_replacement_of_real_verdict_or_non_capacity_errors():
    from pipeline.workers_ai import recover_verdict
    from pipeline.core_ai import evaluate_job_with_ai
    from QA.quality_benchmark import CV, DUTY
    row = dict(title="Junior Backend Engineer", company="Sample", location="Nablus",
               path_fit=True, type_fit=True, description_completeness="full",
               description=DUTY+" Maintain services and test deployments with the platform team.",
               job_url="https://example.org/jobs/1")
    client = _client()
    with patch("pipeline.workers_ai.requests.post") as post:
        for error in (RuntimeError("Forbidden"), RuntimeError("bad request"), ValueError("Invalid JSON")):
            try:
                recover_verdict(client, error, lambda: "unused")
            except Exception as caught:
                assert caught is error
            else:
                raise AssertionError("Unexpected fallback")
        with patch("pipeline.core_llm.call_llm_with_fallback", return_value='{"is_valid":false}'):
            result, evaluated = evaluate_job_with_ai(row, CV, "", "test", backup=client)
        assert evaluated and not result["is_valid"]
        post.assert_not_called()
