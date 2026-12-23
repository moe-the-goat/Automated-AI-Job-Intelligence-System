"""Exercise real cooldown state without sleeping or contacting a provider."""
from unittest.mock import Mock, patch

import pandas as pd

from pipeline import core_llm as llm
from pipeline.core_ats import _employer_board, extract_text_from_html
from pipeline.core_posting import parse_posting_page
from pipeline.evaluation_queue import evaluate_queue
from pipeline.funnel import Funnel, before_ranking
from QA.regression.test_quality_funnel import job, BODY, _prepare_candidates


def simulate(size, failed=(), cooldown=0, limit=25):
    rows = pd.DataFrame([dict(job(i, True), path_fit=True, has_location_evidence=True,
                              _no_known_gap=True, number=i) for i in range(size)])
    audit = Funnel()
    calls = []
    clock = [0.0]

    def advance(delay):
        clock[0] += delay

    def evaluate(frame, provider, **keys):
        idx = frame.number.iat[0]
        calls.append((idx, provider))
        if provider == "gemini":
            advance(5)
            return frame.assign(evaluation_failed=False)
        assert scope.groq_ready_at.get("shared", 0) <= clock[0]
        scope.groq_ready_at["shared"] = clock[0] + cooldown
        return frame.assign(evaluation_failed=idx in failed)

    with llm.verdict_provider_run() as scope, patch("time.monotonic", side_effect=lambda: clock[0]), \
            patch("time.sleep", side_effect=advance):
        scored = evaluate_queue(rows.iloc[:35], rows.iloc[35:], evaluate, audit,
                                secondary_limit=limit, groq_key="shared", cerebras_key="", gemini_key="g")
    return scored, calls, audit.counts["linkedin"]


def test_observed_35_primary_and_23_reserve_can_fit_despite_shared_cooldown():
    scored, calls, audit = simulate(58, failed=(0, 4), cooldown=12)
    assert scored.number.tolist() == list(range(58))
    assert not scored.evaluation_failed.any()
    assert audit["retry"] == 2 and audit["discovery"] == 23
    assert audit["unscored_reserve"] == 0 and len(calls) == 60
    assert calls[1] == (0, "gemini")


def test_real_failures_and_overflow_are_accounted_for():
    scored, calls, audit = simulate(58, failed=range(22))
    assert len(scored) == 38 and len(calls) == 60
    assert audit["retry"] == 22 and audit["discovery"] == 3
    assert audit["unscored_reserve"] == audit["unscored_eligible_path"] == 20
    scored, calls, audit = simulate(9, failed=(2,), limit=0)
    assert len(scored) == 9 and len(calls) == 9 and audit["retry_unavailable"] == 1


def test_plan_uses_input_tokens_and_only_waits_for_partial_refill():
    with patch.dict("os.environ", GROQ_SHARED_LIMITS="true"), llm.verdict_provider_run(), \
            patch("time.monotonic", return_value=42):
        llm._observe_groq_capacity({"x-ratelimit-limit-tokens": "8000",
                                    "x-ratelimit-remaining-tokens": "2500",
                                    "x-ratelimit-reset-tokens": "42s"}, 3200)
        assert 7 < llm.primary_delay("", "a,b") < 8
        assert llm.primary_delay("alternate", "a") == 0


def prepare(items):
    return _prepare_candidates(pd.DataFrame(items), {"paths": ["backend"]}, "entry")


def test_source_cooldown_respects_rate_limit_and_complete_feed_survives():
    audit = Funnel()
    frame = prepare([job(i) for i in range(3)] + [
        dict(job(3, True), job_url_direct="https://jobs.lever.co/acme/abc")])
    response = Mock(status_code=429, headers={"Retry-After": "600"})
    with patch("pipeline.core_posting.requests.get") as get:
        get.return_value.__enter__.return_value = response
        result = before_ranking(frame, ["backend"], BODY, "entry", {}, audit)
    assert get.call_count == 2  # one per independent host
    assert result.company.tolist() == ["Company 3"]
    assert audit.counts["linkedin"]["deferred_rate"] >= 2


def test_no_budget_never_loses_trusted_text_or_promotes_fragments():
    audit = Funnel()
    frame = prepare([dict(job(2, True), job_url_direct="https://jobs.lever.co/acme/abc"),
                     dict(job(3), description=BODY, source="careers_page")])
    with patch("pipeline.core_posting.requests.get") as get:
        result = before_ranking(frame, ["backend"], BODY, "entry", {}, audit, limit=0)
    get.assert_not_called()
    assert result.company.tolist() == ["Company 2"]
    assert audit.counts["linkedin"]["kept_source"] == 1
    assert audit.counts["careers_page"]["unsupported_partial"] == 1


def test_filter_options_are_not_openings_and_external_links_are_ignored():
    url = "https://foothill.na.teamtailor.com/jobs"
    empty = "<select><option>Developer</option></select><h2>No open positions right now</h2>"
    assert "Developer" not in extract_text_from_html(empty)
    assert _employer_board(empty, url, "Sample") == []
    page = '<a href="/jobs/12-backend">Backend Engineer</a><a href="https://other.test/jobs/3">Wrong</a>'
    jobs = _employer_board(page, url, "Sample")
    assert len(jobs) == 1 and jobs[0]["job_url"] == url + "/12-backend"
    assert jobs[0]["description_completeness"] != "full"


def test_employer_detail_must_match_title_and_canonical_url():
    url = "https://vatrin.app/careers/backend"
    page = (f'<link rel="canonical" href="{url}"><main><div><h2>Backend Engineer</h2>'
            f'<p>Responsibilities {BODY} Requirements include SQL.</p></div></main>')
    row = dict(title="Backend Engineer")
    assert parse_posting_page(page, url, row).quality == "verified"
    assert parse_posting_page(page, url + "-2", row) is None
    assert parse_posting_page(page, url, dict(title="Frontend Engineer")) is None


def test_normal_source_reset_is_revisited_before_the_deadline():
    now = [0.0]

    def advance(delay):
        now[0] += delay

    frame = prepare([job(1), job(2), job(3)])
    audit = Funnel()
    limited = Mock(status_code=429, headers={})
    ok = Mock(status_code=200, headers={})
    ok.iter_content.return_value = [f'<h1>Junior Backend Engineer</h1><div id="job-description">{BODY}</div>'.encode()]
    with patch("pipeline.core_posting.requests.get") as get, \
            patch("pipeline.funnel.monotonic", side_effect=lambda: now[0]), \
            patch("pipeline.core_posting.monotonic", side_effect=lambda: now[0]), \
            patch("pipeline.funnel.sleep", side_effect=advance):
        get.return_value.__enter__.side_effect = [limited, ok, ok]
        result = before_ranking(frame, ["backend"], BODY, "entry", {}, audit)
    assert len(result) == 2 and get.call_count == 3
    assert 60 <= now[0] < 150
    assert audit.counts["linkedin"]["resumed_after_wait"] == 1
    assert audit.counts["linkedin"]["deferred"] == 0


def test_explicit_second_duty_counts_but_two_alternatives_do_not():
    from pipeline.cv_evidence import recover
    cv = "Built services with Python and TypeScript.\nBuilt an LLM application."
    languages = "You write code in Python or TypeScript"
    role = languages + " and have built a project with LLMs."
    quote, duty = recover(cv, role, "", "")
    assert quote in cv and quote and duty == role
    assert recover(cv, languages, "", "") == ("", "")
    assert recover(cv.splitlines()[0], role, "", "") == ("", "")
    assert recover(cv, languages + " or have built a project with LLMs.", "", "") == ("", "")
